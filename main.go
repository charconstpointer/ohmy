package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

func main() {
	fmt.Println("starting directory summarizer agent...")
	if err := run(context.Background(), "Summarize the files in current working dir", 10, 10); err != nil {
		fmt.Fprintf(os.Stderr, "agent failed: %v\n", err)
		os.Exit(1)
	}
}

type modelResponse struct {
	Action    string          `json:"action"`
	Tool      string          `json:"tool,omitempty"`
	Args      json.RawMessage `json:"args,omitempty"`
	SummaryMD string          `json:"summary_md,omitempty"`
}

type ollamaMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type ollamaChatResponse struct {
	Message ollamaMessage `json:"message"`
	Error   string        `json:"error,omitempty"`
}

const (
	ollamaModel          = "gemma4:e2b"
	ollamaDefaultBaseURL = "http://localhost:11434"
	ollamaResponseLimit  = 2 * 1024 * 1024
	ollamaTimeout        = 90 * time.Second
)

var modelRawResponse string

func run(ctx context.Context, goal string, maxSteps, maxReads int) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if maxSteps <= 0 {
		return fmt.Errorf("maxSteps must be > 0")
	}
	if maxReads < 0 {
		return fmt.Errorf("maxReads must be >= 0")
	}

	var transcript strings.Builder
	transcript.WriteString(strings.TrimSpace(prompt))
	transcript.WriteString("\n\nuser_goal:\n")
	transcript.WriteString(goal)

	readsUsed := 0
	fmt.Printf("goal: %s\n", goal)
	for step := 1; step <= maxSteps; step++ {
		fmt.Printf("\n[step %d/%d]\n", step, maxSteps)
		if err := ctx.Err(); err != nil {
			return err
		}

		if err := callModel(ctx, transcript.String()); err != nil {
			return fmt.Errorf("callModel step %d: %w", step, err)
		}

		raw := strings.TrimSpace(modelRawResponse)
		if raw == "" {
			return fmt.Errorf("empty model response at step %d", step)
		}

		var resp modelResponse
		if err := json.Unmarshal([]byte(raw), &resp); err != nil {
			return fmt.Errorf("invalid model response at step %d: %w", step, err)
		}

		transcript.WriteString("\n\nassistant:\n")
		transcript.WriteString(raw)

		switch resp.Action {
		case "tool", "list_files", "read_file":
			toolName := strings.TrimSpace(resp.Tool)
			if resp.Action != "tool" {
				toolName = resp.Action
			}
			if toolName == "" {
				return fmt.Errorf("missing tool name at step %d", step)
			}

			toolArgs, err := resolveToolArgs(raw, resp.Args)
			if err != nil {
				return fmt.Errorf("resolve tool args at step %d: %w", step, err)
			}

			fmt.Printf("action=tool tool=%s\n", toolName)
			toolOut, consumedRead, err := executeTool(toolName, toolArgs, maxReads-readsUsed)
			if err != nil {
				return fmt.Errorf("tool %q failed at step %d: %w", toolName, step, err)
			}
			if consumedRead {
				readsUsed++
			}
			fmt.Printf("tool result captured (%d bytes), reads=%d/%d\n", len(toolOut), readsUsed, maxReads)

			transcript.WriteString("\n\ntool_result:\n")
			transcript.WriteString(toolOut)

		case "finish":
			if strings.TrimSpace(resp.SummaryMD) == "" {
				return fmt.Errorf("empty finish summary at step %d", step)
			}
			fmt.Println("action=finish")
			fmt.Println("\n===== summary =====")
			fmt.Println(resp.SummaryMD)
			return nil

		default:
			return fmt.Errorf("unsupported action %q at step %d", resp.Action, step)
		}
	}

	return fmt.Errorf("max steps reached without finish")
}

func resolveToolArgs(raw string, explicit json.RawMessage) (json.RawMessage, error) {
	trimmedExplicit := bytes.TrimSpace(explicit)
	if len(trimmedExplicit) > 0 && !bytes.Equal(trimmedExplicit, []byte("null")) {
		return trimmedExplicit, nil
	}

	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &obj); err != nil {
		return nil, err
	}

	delete(obj, "action")
	delete(obj, "tool")
	delete(obj, "summary_md")

	if len(obj) == 0 {
		return json.RawMessage(`{}`), nil
	}

	out, err := json.Marshal(obj)
	if err != nil {
		return nil, err
	}
	return json.RawMessage(out), nil
}

func executeTool(tool string, rawArgs json.RawMessage, readsLeft int) (result string, consumedRead bool, err error) {
	switch tool {
	case "list_files":
		var args struct {
			Path string `json:"path"`
		}
		if len(rawArgs) > 0 {
			if err := json.Unmarshal(rawArgs, &args); err != nil {
				return "", false, fmt.Errorf("invalid list_files args: %w", err)
			}
		}

		files, err := listFiles(args.Path)
		if err != nil {
			return "", false, err
		}
		payload, err := json.Marshal(struct {
			Files []string `json:"files"`
		}{Files: files})
		if err != nil {
			return "", false, err
		}
		return string(payload), false, nil

	case "read_file":
		if readsLeft <= 0 {
			return "", false, fmt.Errorf("read limit reached")
		}

		var args struct {
			Path     string `json:"path"`
			MaxChars int    `json:"max_chars"`
		}
		if len(rawArgs) > 0 {
			if err := json.Unmarshal(rawArgs, &args); err != nil {
				return "", false, fmt.Errorf("invalid read_file args: %w", err)
			}
		}
		if strings.TrimSpace(args.Path) == "" {
			return "", false, fmt.Errorf("read_file path is required")
		}

		f, err := os.Open(filepath.Clean(args.Path))
		if err != nil {
			return "", false, err
		}
		defer f.Close()

		if info, err := f.Stat(); err != nil {
			return "", false, err
		} else if info.IsDir() {
			return "", false, fmt.Errorf("read_file path is a directory: %s", args.Path)
		}

		content, err := readFileWithLimit(f, args.MaxChars)
		if err != nil {
			return "", false, err
		}

		payload, err := json.Marshal(struct {
			Path    string `json:"path"`
			Content string `json:"content"`
		}{
			Path:    args.Path,
			Content: string(content),
		})
		if err != nil {
			return "", false, err
		}
		return string(payload), true, nil

	default:
		return "", false, fmt.Errorf("unknown tool %q", tool)
	}
}

const strictModelSystemPrompt = `You are a strict JSON-only directory summarizer agent.
Return exactly one JSON object and nothing else.
Never output markdown, prose, analysis, or code fences.
Allowed formats:
1) {"action":"tool","tool":"list_files","args":{"path":"."}}
2) {"action":"tool","tool":"read_file","args":{"path":"FILE","max_chars":12000}}
3) {"action":"finish","summary_md":"..."}`

func callModel(ctx context.Context, messages string) error {
	attempts := []string{
		messages,
		messages + "\n\nIMPORTANT: Return only one JSON object and nothing else.",
		messages + "\n\nLAST WARNING: output raw JSON only. If not done, call one tool; if done, return finish.",
	}

	var lastContent string
	var lastErr error
	for i, msg := range attempts {
		content, err := requestModelContent(ctx, msg)
		if err != nil {
			return err
		}
		lastContent = content

		jsonObj, err := extractFirstJSONObject(content)
		if err == nil {
			modelRawResponse = jsonObj
			return nil
		}

		lastErr = err
		if i < len(attempts)-1 {
			fmt.Println("model returned non-JSON output; retrying with stricter JSON reminder...")
		}
	}

	return fmt.Errorf("model output must be one json object: %w (raw=%s)", lastErr, previewSnippet(lastContent, 280))
}

func requestModelContent(ctx context.Context, message string) (string, error) {
	baseURL := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if baseURL == "" {
		baseURL = ollamaDefaultBaseURL
	}
	if !strings.Contains(baseURL, "://") {
		baseURL = "http://" + baseURL
	}
	endpoint := strings.TrimRight(baseURL, "/") + "/api/chat"

	payload, err := json.Marshal(struct {
		Model    string          `json:"model"`
		Messages []ollamaMessage `json:"messages"`
		Stream   bool            `json:"stream"`
		Format   any             `json:"format"`
		Options  map[string]any  `json:"options,omitempty"`
	}{
		Model: ollamaModel,
		Messages: []ollamaMessage{
			{Role: "system", Content: strictModelSystemPrompt},
			{Role: "user", Content: message},
		},
		Stream: false,
		Format: responseJSONSchema(),
		Options: map[string]any{
			"temperature": 0,
		},
	})
	if err != nil {
		return "", fmt.Errorf("marshal ollama request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return "", fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: ollamaTimeout}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("ollama request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, ollamaResponseLimit))
	if err != nil {
		return "", fmt.Errorf("read ollama response: %w", err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("ollama http %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}

	var out ollamaChatResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return "", fmt.Errorf("decode ollama response: %w", err)
	}
	if strings.TrimSpace(out.Error) != "" {
		return "", fmt.Errorf("ollama error: %s", strings.TrimSpace(out.Error))
	}

	content := strings.TrimSpace(out.Message.Content)
	if content == "" {
		return "", fmt.Errorf("ollama returned empty content")
	}

	return content, nil
}

func responseJSONSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action": map[string]any{
				"type": "string",
				"enum": []string{"tool", "finish", "list_files", "read_file"},
			},
			"tool": map[string]any{
				"type": "string",
			},
			"args": map[string]any{
				"type":                 "object",
				"additionalProperties": true,
			},
			"summary_md": map[string]any{
				"type": "string",
			},
		},
		"required":             []string{"action"},
		"additionalProperties": true,
	}
}

func previewSnippet(s string, maxRunes int) string {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return `""`
	}

	runes := []rune(trimmed)
	if len(runes) > maxRunes {
		trimmed = string(runes[:maxRunes]) + "..."
	}
	return fmt.Sprintf("%q", trimmed)
}

func extractFirstJSONObject(s string) (string, error) {
	start := strings.IndexByte(s, '{')
	if start == -1 {
		return "", fmt.Errorf("no json object found")
	}

	depth := 0
	inString := false
	escaped := false

	for i := start; i < len(s); i++ {
		ch := s[i]

		if inString {
			if escaped {
				escaped = false
				continue
			}
			switch ch {
			case '\\':
				escaped = true
			case '"':
				inString = false
			}
			continue
		}

		switch ch {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				candidate := strings.TrimSpace(s[start : i+1])
				var tmp any
				if err := json.Unmarshal([]byte(candidate), &tmp); err != nil {
					return "", fmt.Errorf("invalid json object: %w", err)
				}
				return candidate, nil
			}
		}
	}

	return "", fmt.Errorf("unterminated json object")
}

func listFiles(path string) ([]string, error) {
	if strings.TrimSpace(path) == "" {
		path = "."
	}

	root := filepath.Clean(path)
	files := make([]string, 0, 64)

	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}

		if p == root {
			return nil
		}

		name := d.Name()

		if d.IsDir() {
			if shouldSkipDir(name) {
				return filepath.SkipDir
			}
			return nil
		}

		if shouldSkipFile(name) {
			return nil
		}

		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	if err != nil {
		return nil, err
	}

	sort.Strings(files)
	return files, nil
}

func shouldSkipDir(name string) bool {
	switch name {
	case ".git", ".hg", ".svn", "vendor", "node_modules", "build", "dist", "out", "coverage", ".next", ".cache":
		return true
	default:
		return false
	}
}

func shouldSkipFile(name string) bool {
	lower := strings.ToLower(name)
	if strings.HasSuffix(lower, ".gen.go") {
		return true
	}
	if strings.HasSuffix(lower, ".min.js") || strings.HasSuffix(lower, ".map") {
		return true
	}
	return false
}

const (
	defaultMaxReadChars = 12000
	truncatedSuffix     = "\n...[truncated]"
)

func readFile(r io.Reader) ([]byte, error) {
	return readFileWithLimit(r, defaultMaxReadChars)
}

func readFileWithLimit(r io.Reader, maxChars int) ([]byte, error) {
	if r == nil {
		return nil, errors.New("nil reader")
	}

	limit := resolveReadLimit(maxChars)
	buf, err := io.ReadAll(io.LimitReader(r, int64(limit+1)))
	if err != nil {
		return nil, err
	}

	return truncateToLimit(buf, limit), nil
}

func resolveReadLimit(maxChars int) int {
	if maxChars <= 0 || maxChars > defaultMaxReadChars {
		return defaultMaxReadChars
	}
	return maxChars
}

func truncateToLimit(buf []byte, limit int) []byte {
	if limit <= 0 {
		return []byte{}
	}
	if len(buf) <= limit {
		return buf
	}

	suffix := []byte(truncatedSuffix)
	if limit <= len(suffix) {
		return suffix[:limit]
	}

	keep := limit - len(suffix)
	out := make([]byte, 0, limit)
	out = append(out, buf[:keep]...)
	out = append(out, suffix...)
	return out
}

const prompt = `
you are a directory summarizer agent.

you can use these tools:
- list_files(path="."): list files in the directory
- read_file(path, max_chars=12000): read a text file
- finish(summary_md): finish with a markdown summary

rules:
- return exactly one json object per turn
- either call one tool or finish
- do not invent facts from files you did not inspect
- cite file paths inline
- ignore generated/vendor/build files
- prefer readme, package/config files, entrypoints, and core source files
- max 12 file reads
- summarize:
  1. what this directory is
  2. likely entrypoints
  3. important files/modules
  4. dependencies/config
  5. risks/unknowns
  6. files inspected
  7. files not inspected but possibly relevant

tool call format:
{"action":"tool","tool":"list_files","args":{"path":"."}}

finish format:
{"action":"finish","summary_md":"..."}
`
