package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// chatSchemaUpstream is a Responses API that turns each request into Chat
// Completions and checks the content parts against that schema: a
// reasoning item carrying any part is refused with pydantic's words for a
// discriminated union, which name the part rather than the input item.
type chatSchemaUpstream struct {
	mu     sync.Mutex
	inputs [][]map[string]any
}

func (u *chatSchemaUpstream) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	var q struct {
		Input []map[string]any `json:"input"`
	}
	json.Unmarshal(b, &q)
	u.mu.Lock()
	u.inputs = append(u.inputs, q.Input)
	u.mu.Unlock()
	for _, it := range q.Input {
		c, _ := it["content"].([]any)
		if it["type"] != "reasoning" || len(c) == 0 {
			continue
		}
		text := ""
		if p, ok := c[0].(map[string]any); ok {
			if s, ok := p["text"].(string); ok {
				text = s
			}
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		io.WriteString(w, `{"error":{"message":"4 validation errors for ValidatorIterator\n`+
			`0.ChatCompletionContentPartTextParam.type\n  Input should be 'text' [type=literal_error, input_value='reasoning_text', input_type=str]\n`+
			`0.ChatCompletionContentPartImageParam.image_url\n  Field required [type=missing, input_value={'text': '`+text+`', 'type': 'reasoning_text'}, input_type=dict]\n`+
			`0.ChatCompletionContentPartImageParam.type\n  Input should be 'image_url' [type=literal_error, input_value='reasoning_text', input_type=str]\n`+
			`0.File.type\n  Input should be 'file' [type=literal_error, input_value='reasoning_text', input_type=str]","type":"invalid_request_error"}}`)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	io.WriteString(w, sse(
		`data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}`,
		`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"DONE"}]}}`,
		`data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`))
}

func (u *chatSchemaUpstream) asked() [][]map[string]any {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([][]map[string]any(nil), u.inputs...)
}

// A DeepSeek model behind a Responses API that checks the content parts
// as Chat Completions does (its own schema turns it into Chat) is refused
// a reasoning item with its text in it: pydantic names the part
// (ChatCompletionContentPartTextParam.type) and no input item, so the
// item is found in the body. The turn after a tool call is the one
// refused, because magpie writes the step's reasoning (#1592, #1822) for
// a DeepSeek model. It is asked again without the part, and the next turn
// goes without it at once.
func TestReasoningTextLeftOutWhereChatSchemaRefused(t *testing.T) {
	fresh(t)
	u := &chatSchemaUpstream{}
	srv := httptest.NewServer(u)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: "relay", Name: "Relay", Key: "k",
		Models: []string{"deepseek-flash"}, Responses: srv.URL + "/v1"}); err != nil {
		t.Fatal(err)
	}
	s := New()
	rec := codexPostTo(s, deepseekTurn("relay/deepseek-flash"))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "DONE") && !strings.Contains(rec.Body.String(), "RE9ORQ") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	got := u.asked()
	if len(got) != 2 {
		t.Fatalf("asked %d times, want again once after the schema's 400", len(got))
	}
	if reasoningTexts(got[0]) == 0 {
		t.Errorf("first ask carried no reasoning text: %v", got[0])
	}
	if reasoningTexts(got[1]) != 0 {
		t.Errorf("asked again with reasoning text: %v", got[1])
	}
	// everything but that part is kept
	before, after := kinds(got[0]), kinds(got[1])
	for _, k := range []string{"message", "function_call", "function_call_output"} {
		if after[k] == 0 || after[k] != before[k] {
			t.Errorf("%s: %d asked again, %d first", k, after[k], before[k])
		}
	}

	// the next turn goes without it at once
	rec = codexPostTo(s, deepseekTurn("relay/deepseek-flash"))
	if got = u.asked(); rec.Code != 200 || len(got) != 3 || reasoningTexts(got[2]) != 0 {
		t.Fatalf("again: %d, %d asks", rec.Code, len(got))
	}
}

// The same refusal reaches a request relayed as Codex sent it, which
// magpie leads each step of with reasoning too (#1592, #1822): the host
// is asked again without the part, and not sent one again.
func TestReasoningTextLeftOutWhereChatSchemaRefusedRelayed(t *testing.T) {
	fresh(t)
	u := &chatSchemaUpstream{}
	srv := httptest.NewServer(u)
	t.Cleanup(srv.Close)
	if err := provider.Save(provider.Provider{ID: "clash", Name: "Clash", Key: "k",
		Models: []string{"deepseek-flash"}, Responses: srv.URL + "/v1", CodexAsSent: true}); err != nil {
		t.Fatal(err)
	}
	s := New()
	for i := 0; i < 2; i++ {
		rec := codexPostTo(s, deepseekTurn("clash/deepseek-flash"))
		if rec.Code != 200 || !strings.Contains(rec.Body.String(), "RE9ORQ") && !strings.Contains(rec.Body.String(), "DONE") {
			t.Fatalf("turn %d: %d %s", i, rec.Code, rec.Body)
		}
	}
	got := u.asked()
	if len(got) != 3 {
		t.Fatalf("asked %d times, want the refusal, once more, and the next turn at once", len(got))
	}
	if reasoningTexts(got[1]) != 0 || reasoningTexts(got[2]) != 0 {
		t.Errorf("asked again with reasoning text: %v", got[1:])
	}
	if after, before := kinds(got[1]), kinds(got[0]); after["function_call_output"] != before["function_call_output"] {
		t.Errorf("asked again without its tool results: %v", got[1])
	}
}
