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

package engineadapter

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-kv-cache/pkg/kvevents"
)

const ownershipBlockSize = 4

func sglangMapStored(t *testing.T, hash uint64, owner any) msgpack.RawMessage {
	t.Helper()
	event := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{hash},
		"parent_block_hash": nil,
		"token_ids":         []uint32{1, 2, 3, 4},
		"block_size":        ownershipBlockSize,
		"medium":            "GPU",
	}
	if owner != nil {
		event["ownership"] = owner
	}
	raw, err := msgpack.Marshal(event)
	require.NoError(t, err)
	return raw
}

func sglangMapRemoved(t *testing.T, hash uint64, owner any) msgpack.RawMessage {
	t.Helper()
	event := map[string]any{
		"type":         "BlockRemoved",
		"block_hashes": []any{hash},
		"medium":       "GPU",
	}
	if owner != nil {
		event["ownership"] = owner
	}
	raw, err := msgpack.Marshal(event)
	require.NoError(t, err)
	return raw
}

func sglangBatch(t *testing.T, events ...msgpack.RawMessage) []byte {
	t.Helper()
	payload, err := msgpack.Marshal([]any{1.0, events, nil})
	require.NoError(t, err)
	return payload
}

// SGLang tags events from a storage backend with ownership; consumers that do
// not know the owner must skip them. The rest of the batch is kept in order,
// and an explicit null ownership is SGLang's own memory.
func TestSGLangParseMessage_SkipsEventsOwnedByOtherBackends(t *testing.T) {
	adapter := NewSGLangAdapter()
	cleared, err := msgpack.Marshal(map[string]any{"type": "AllBlocksCleared"})
	require.NoError(t, err)
	nullOwner, err := msgpack.Marshal(map[string]any{
		"type": "BlockRemoved", "block_hashes": []any{uint64(300)}, "ownership": nil,
	})
	require.NoError(t, err)

	payload := sglangBatch(t,
		sglangMapStored(t, 100, "other-backend"),
		sglangMapStored(t, 100, nil),
		sglangMapRemoved(t, 100, "other-backend"),
		sglangMapRemoved(t, 200, nil),
		nullOwner,
		cleared,
	)
	_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
	require.NoError(t, err)
	require.Len(t, batch.Events, 4)

	stored, ok := batch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected the unowned BlockStored")
	assert.Equal(t, []uint64{100}, stored.BlockHashes)
	removed, ok := batch.Events[1].(*kvevents.BlockRemovedEvent)
	require.True(t, ok, "expected the unowned BlockRemoved")
	assert.Equal(t, []uint64{200}, removed.BlockHashes)
	removed, ok = batch.Events[2].(*kvevents.BlockRemovedEvent)
	require.True(t, ok, "a null ownership is SGLang's own memory")
	assert.Equal(t, []uint64{300}, removed.BlockHashes)
	_, ok = batch.Events[3].(*kvevents.AllBlocksClearedEvent)
	assert.True(t, ok)
}

// A batch of only owned events parses to an empty batch, not an error.
func TestSGLangParseMessage_OnlyOwnedEvents(t *testing.T) {
	adapter := NewSGLangAdapter()
	payload := sglangBatch(t, sglangMapStored(t, 100, "other-backend"), sglangMapRemoved(t, 100, "other-backend"))
	_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
	require.NoError(t, err)
	assert.Empty(t, batch.Events)
}

// A non-string ownership is malformed and fails the batch like other bad fields.
func TestSGLangParseMessage_MalformedOwnership(t *testing.T) {
	adapter := NewSGLangAdapter()
	payload := sglangBatch(t, sglangMapStored(t, 100, []any{1}))
	_, _, _, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
	require.Error(t, err)
}

// End to end through the pool: an owned store, then an unowned store and an
// unowned removal of the same hash and tier, leave the block out of the index.
// Without the skip the owned store holds a second reference and the block
// stays indexed.
func TestSGLangOwnedStoreDoesNotKeepBlockIndexed(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: ownershipBlockSize,
		HashSeed:        "test",
	})
	require.NoError(t, err)
	cfg := kvevents.DefaultConfig()
	cfg.Concurrency = 1
	pool := kvevents.NewPool(cfg, idx, tp, NewSGLangAdapter())
	pool.Start(ctx)
	defer pool.Shutdown(ctx)

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, []uint32{1, 2, 3, 4}, "m", nil)
	require.NoError(t, err)
	require.Len(t, keys, 1)
	marker, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, []uint32{5, 6, 7, 8}, "m", nil)
	require.NoError(t, err)

	pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: sglangBatch(t,
		sglangMapStored(t, 100, "other-backend"),
		sglangMapStored(t, 100, nil),
		sglangMapRemoved(t, 100, nil),
	)})
	// A later message on the same pod is processed after the first one; once its
	// block is indexed the first message has been applied.
	markerStored, err := msgpack.Marshal(map[string]any{
		"type": "BlockStored", "block_hashes": []any{uint64(900)}, "parent_block_hash": nil,
		"token_ids": []uint32{5, 6, 7, 8}, "block_size": ownershipBlockSize, "medium": "GPU",
	})
	require.NoError(t, err)
	pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: sglangBatch(t, markerStored)})

	require.Eventually(t, func() bool {
		result, err := idx.Lookup(ctx, marker, nil)
		return err == nil && len(result[marker[0]]) == 1
	}, 5*time.Second, 10*time.Millisecond)

	result, err := idx.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	assert.Empty(t, result[keys[0]], "the owned store must not keep the block indexed")
}
