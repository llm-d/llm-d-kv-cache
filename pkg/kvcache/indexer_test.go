/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kvcache_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache"
	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-kv-cache/pkg/tokenization"
	"github.com/llm-d/llm-d-kv-cache/pkg/tokenization/types"
	"github.com/llm-d/llm-d-kv-cache/pkg/utils/logging"
)

// --- mock implementations ---------------------------------------------------

// mockTokenProcessor implements kvblock.TokenProcessor for testing.
// It records the tokens it receives so tests can assert on them.
type mockTokenProcessor struct {
	blockKeys             []kvblock.BlockHash
	receivedTokens        []uint32
	receivedExtraFeatures []*kvblock.BlockExtraFeatures
}

func (m *mockTokenProcessor) TokensToKVBlockKeys(
	_ kvblock.BlockHash, tokens []uint32, _ string, extraFeatures []*kvblock.BlockExtraFeatures,
) ([]kvblock.BlockHash, error) {
	m.receivedTokens = tokens
	m.receivedExtraFeatures = extraFeatures
	return m.blockKeys, nil
}

func (m *mockTokenProcessor) BlockSize() int {
	return 16
}

// mockTokenizersPool implements kvcache.TokenizersPool for testing.
type mockTokenizersPool struct {
	tokens   []uint32
	features *tokenization.MultiModalFeatures
}

func (m *mockTokenizersPool) Tokenize(_ *types.RenderChatRequest, _ string) ([]uint32, *tokenization.MultiModalFeatures) {
	return m.tokens, m.features
}

func (m *mockTokenizersPool) Run(_ context.Context) {}

func (m *mockTokenizersPool) SetTokenizer(_ tokenization.Tokenizer, _ string) {}

// --- helpers ----------------------------------------------------------------

const (
	testModel = "test-model"
	testPodA  = "pod-a"
	testPodB  = "pod-b"
)

func u64ToBlockKeys(keys []uint64) []kvblock.BlockHash {
	out := make([]kvblock.BlockHash, len(keys))
	for i, k := range keys {
		out[i] = kvblock.BlockHash(k)
	}
	return out
}

// newTestIndexer creates an Indexer backed by an in-memory index, a mock
// tokenizers pool, and a LongestPrefixScorer using the project's default
// backend weights.
func newTestIndexer(t *testing.T, tp kvblock.TokenProcessor, pool kvcache.TokenizersPool) *kvcache.Indexer {
	t.Helper()

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	scorer, err := kvcache.NewKVBlockScorer(kvcache.DefaultKVBlockScorerConfig())
	require.NoError(t, err)

	return kvcache.NewIndexerForTest(tp, idx, scorer, pool)
}

// populateIndex inserts block-key -> pod entries into the index.
func populateIndex(t *testing.T, idx kvblock.Index, entries map[kvblock.BlockHash][]kvblock.PodEntry) {
	t.Helper()
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	for key, pods := range entries {
		err := idx.Add(ctx, []kvblock.BlockHash{key}, []kvblock.BlockHash{key}, pods)
		require.NoError(t, err)
	}
}

// --- scoring tests (shared scenarios) ---------------------------------------

// scoringTestCase defines a scenario exercised through both GetPodScores and
// ScoreTokens.
type scoringTestCase struct {
	name           string
	blockKeys      []uint64
	tokens         []uint32
	indexEntries   map[kvblock.BlockHash][]kvblock.PodEntry
	podIdentifiers []string
	wantScores     map[string]float64 // expected pod -> score (checked with InDelta)
	wantNil        bool               // if true, expect nil scores (not just empty)
}

var scoringTests = []scoringTestCase{
	{
		name:      "empty tokens",
		blockKeys: nil,
		tokens:    nil,
		wantNil:   true,
	},
	{
		name:       "no matching pods",
		blockKeys:  []uint64{100, 200, 300},
		tokens:     []uint32{1, 2, 3},
		wantScores: map[string]float64{},
	},
	{
		name:      "single pod full match",
		blockKeys: []uint64{10, 20, 30},
		tokens:    []uint32{1, 2, 3},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
			20: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
			30: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		},
		wantScores: map[string]float64{testPodA: 3.0},
	},
	{
		name:      "multiple pods",
		blockKeys: []uint64{10, 20, 30},
		tokens:    []uint32{1, 2, 3},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
			20: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
			30: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
			},
		},
		wantScores: map[string]float64{testPodA: 3.0, testPodB: 2.0},
	},
	{
		name:      "mixed device tiers",
		blockKeys: []uint64{10, 20},
		tokens:    []uint32{1, 2},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
			20: {{PodIdentifier: testPodA, DeviceTier: "cpu"}},
		},
		wantScores: map[string]float64{testPodA: 1.8}, // gpu(1.0) + cpu(0.8)
	},
	{
		name:      "pod identifier filter",
		blockKeys: []uint64{10, 20},
		tokens:    []uint32{1, 2},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
			20: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
		},
		podIdentifiers: []string{testPodA},
		wantScores:     map[string]float64{testPodA: 2.0},
	},
	{
		name:      "prefix break",
		blockKeys: []uint64{10, 20, 30},
		tokens:    []uint32{1, 2, 3},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
			20: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				// testPodB missing => prefix breaks for podB
			},
			30: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
		},
		wantScores: map[string]float64{testPodA: 3.0, testPodB: 1.0},
	},
	{
		name:      "empty pod identifiers returns all",
		blockKeys: []uint64{10},
		tokens:    []uint32{1},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {
				{PodIdentifier: testPodA, DeviceTier: "gpu"},
				{PodIdentifier: testPodB, DeviceTier: "gpu"},
			},
		},
		podIdentifiers: []string{},
		wantScores:     map[string]float64{testPodA: 1.0, testPodB: 1.0},
	},
	{
		name:      "deterministic",
		blockKeys: []uint64{10, 20},
		tokens:    []uint32{42, 43},
		indexEntries: map[kvblock.BlockHash][]kvblock.PodEntry{
			10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
			20: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		},
		wantScores: map[string]float64{testPodA: 2.0},
	},
}

// assertScores verifies that the returned scores match expectations.
func assertScores(t *testing.T, tt *scoringTestCase, scores map[string]float64, err error) {
	t.Helper()
	require.NoError(t, err)

	if tt.wantNil {
		assert.Nil(t, scores, "expected nil scores")
		return
	}

	require.Len(t, scores, len(tt.wantScores), "unexpected number of scored pods")
	for pod, want := range tt.wantScores {
		require.Contains(t, scores, pod, "missing pod %q in scores", pod)
		assert.InDelta(t, want, scores[pod], 0.0001, "pod %q score mismatch", pod)
	}
}

func TestGetPodScores(t *testing.T) {
	for _, tt := range scoringTests {
		t.Run(tt.name, func(t *testing.T) {
			tp := &mockTokenProcessor{blockKeys: u64ToBlockKeys(tt.blockKeys)}
			pool := &mockTokenizersPool{tokens: tt.tokens}
			indexer := newTestIndexer(t, tp, pool)

			ctx := logging.NewTestLoggerIntoContext(context.Background())
			if tt.indexEntries != nil {
				populateIndex(t, indexer.KVBlockIndex(), tt.indexEntries)
			}

			scores, err := indexer.GetPodScores(ctx, nil, "hello", testModel, tt.podIdentifiers)
			assertScores(t, &tt, scores, err)
		})
	}
}

func TestScoreTokens(t *testing.T) {
	for _, tt := range scoringTests {
		t.Run(tt.name, func(t *testing.T) {
			tp := &mockTokenProcessor{blockKeys: u64ToBlockKeys(tt.blockKeys)}
			indexer := newTestIndexer(t, tp, &mockTokenizersPool{})

			ctx := logging.NewTestLoggerIntoContext(context.Background())
			if tt.indexEntries != nil {
				populateIndex(t, indexer.KVBlockIndex(), tt.indexEntries)
			}

			scores, err := indexer.ScoreTokens(ctx, tt.tokens, testModel, tt.podIdentifiers, nil)
			assertScores(t, &tt, scores, err)
		})
	}
}

// --- GetPodScores-specific tests --------------------------------------------
// These cover behavior unique to GetPodScores that ScoreTokens
// does not have (i.e. prompt truncation).

func TestGetPodScores_TruncatePromptTokens(t *testing.T) {
	// The mock pool returns 5 tokens. With TruncatePromptTokens=3, only
	// the last 3 tokens (300, 400, 500) should be passed to the token
	// processor. We verify this via tp.receivedTokens.
	blockKeys := u64ToBlockKeys([]uint64{10, 20, 30})
	tp := &mockTokenProcessor{blockKeys: blockKeys}
	pool := &mockTokenizersPool{tokens: []uint32{100, 200, 300, 400, 500}}
	indexer := newTestIndexer(t, tp, pool)

	ctx := logging.NewTestLoggerIntoContext(context.Background())
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		20: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		30: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	truncateLimit := 3
	renderReq := &types.RenderChatRequest{
		TruncatePromptTokens: &truncateLimit,
	}

	scores, err := indexer.GetPodScores(ctx, renderReq, "", testModel, nil)
	require.NoError(t, err)
	require.Contains(t, scores, testPodA)
	assert.InDelta(t, 3.0, scores[testPodA], 0.0001)
	assert.Equal(t, []uint32{300, 400, 500}, tp.receivedTokens,
		"token processor should receive only the last 3 tokens after truncation")
}

// mmPromptTokens returns a 48-token prompt (three 16-token blocks) of
// distinct tokens 0..47 for the multimodal truncation tests.
func mmPromptTokens() []uint32 {
	out := make([]uint32, 0, 48)
	for i := range uint32(48) {
		out = append(out, i)
	}
	return out
}

func TestTruncatePromptTokens_ShiftsMultimodalPlaceholders(t *testing.T) {
	// The mock processor uses 16-token blocks. The full prompt is 48 tokens
	// (3 blocks) with an image filling tokens 32..48 (block 2) and another
	// filling tokens 0..16 (block 0). Truncating to the last 32 tokens drops
	// the first image and leaves the second one in block 1 of the truncated
	// prompt, which is where the engine sees it.
	features := &tokenization.MultiModalFeatures{
		MMHashes: map[string][]string{"image": {"img-cut", "img-kept"}},
		MMPlaceholders: map[string][]kvblock.PlaceholderRange{
			"image": {{Offset: 0, Length: 16}, {Offset: 32, Length: 16}},
		},
	}
	truncateLimit := 32
	renderReq := &types.RenderChatRequest{TruncatePromptTokens: &truncateLimit}
	want := []*kvblock.BlockExtraFeatures{
		nil,
		{MMHashes: []kvblock.MMHash{{Hash: "img-kept"}}},
	}

	t.Run("GetPodScores", func(t *testing.T) {
		tp := &mockTokenProcessor{}
		indexer := newTestIndexer(t, tp, &mockTokenizersPool{tokens: mmPromptTokens(), features: features})
		ctx := logging.NewTestLoggerIntoContext(context.Background())

		_, err := indexer.GetPodScores(ctx, renderReq, "", testModel, nil)
		require.NoError(t, err)
		assert.Equal(t, mmPromptTokens()[16:], tp.receivedTokens)
		assert.Equal(t, want, tp.receivedExtraFeatures)
	})

	t.Run("ComputeBlockKeys", func(t *testing.T) {
		tp := &mockTokenProcessor{}
		indexer := newTestIndexer(t, tp, &mockTokenizersPool{tokens: mmPromptTokens(), features: features})
		ctx := logging.NewTestLoggerIntoContext(context.Background())

		_, err := indexer.ComputeBlockKeys(ctx, renderReq, "", testModel)
		require.NoError(t, err)
		assert.Equal(t, mmPromptTokens()[16:], tp.receivedTokens)
		assert.Equal(t, want, tp.receivedExtraFeatures)
	})

	// The tokenizer's features must not be rewritten in place.
	assert.Equal(t, []kvblock.PlaceholderRange{{Offset: 0, Length: 16}, {Offset: 32, Length: 16}},
		features.MMPlaceholders["image"])
	assert.Equal(t, []string{"img-cut", "img-kept"}, features.MMHashes["image"])
}

func TestTruncatePromptTokens_DropsMultimodalItemSplitByCut(t *testing.T) {
	// An image at tokens 8..24 straddles the cut at token 16 when keeping the
	// last 32 of 48 tokens. vLLM rejects such a request, so the item must not
	// taint any block of the truncated prompt.
	tp := &mockTokenProcessor{}
	pool := &mockTokenizersPool{
		tokens: mmPromptTokens(),
		features: &tokenization.MultiModalFeatures{
			MMHashes:       map[string][]string{"image": {"img-split"}},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 8, Length: 16}}},
		},
	}
	indexer := newTestIndexer(t, tp, pool)
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	truncateLimit := 32
	_, err := indexer.GetPodScores(ctx, &types.RenderChatRequest{TruncatePromptTokens: &truncateLimit},
		"", testModel, nil)
	require.NoError(t, err)
	assert.Equal(t, mmPromptTokens()[16:], tp.receivedTokens)
	assert.Nil(t, tp.receivedExtraFeatures)
}

func TestGetPodScores_TruncateNoOp(t *testing.T) {
	// TruncatePromptTokens is set but larger than the token count — no
	// truncation should happen, all tokens are passed through.
	blockKeys := u64ToBlockKeys([]uint64{10, 20})
	tp := &mockTokenProcessor{blockKeys: blockKeys}
	pool := &mockTokenizersPool{tokens: []uint32{1, 2}}
	indexer := newTestIndexer(t, tp, pool)

	ctx := logging.NewTestLoggerIntoContext(context.Background())
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		20: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	truncateLimit := 100 // larger than token count
	renderReq := &types.RenderChatRequest{
		TruncatePromptTokens: &truncateLimit,
	}

	scores, err := indexer.GetPodScores(ctx, renderReq, "", testModel, nil)
	require.NoError(t, err)
	require.Contains(t, scores, testPodA)
	assert.InDelta(t, 2.0, scores[testPodA], 0.0001)
	assert.Equal(t, []uint32{1, 2}, tp.receivedTokens,
		"token processor should receive all tokens when limit exceeds count")
}

func TestGetPodScores_TruncateZero(t *testing.T) {
	// TruncatePromptTokens=0 should not truncate (the code checks limit > 0).
	blockKeys := u64ToBlockKeys([]uint64{10, 20})
	tp := &mockTokenProcessor{blockKeys: blockKeys}
	pool := &mockTokenizersPool{tokens: []uint32{1, 2}}
	indexer := newTestIndexer(t, tp, pool)

	ctx := logging.NewTestLoggerIntoContext(context.Background())
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
		20: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	truncateLimit := 0
	renderReq := &types.RenderChatRequest{
		TruncatePromptTokens: &truncateLimit,
	}

	scores, err := indexer.GetPodScores(ctx, renderReq, "", testModel, nil)
	require.NoError(t, err)
	require.Contains(t, scores, testPodA)
	assert.InDelta(t, 2.0, scores[testPodA], 0.0001, "zero limit should not truncate")
	assert.Equal(t, []uint32{1, 2}, tp.receivedTokens,
		"token processor should receive all tokens when limit is zero")
}
