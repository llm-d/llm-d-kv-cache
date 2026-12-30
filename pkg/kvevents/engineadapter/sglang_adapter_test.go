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

package engineadapter //nolint:testpackage // Tests access unexported functions

import (
	"encoding/hex"
	"math"
	"testing"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvevents"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
)

// TestSGLangShardingKey tests the sharding key extraction.
func TestSGLangShardingKey(t *testing.T) {
	adapter := NewSGLangAdapter()
	assert.Equal(t, "pod-123", adapter.ShardingKey(&kvevents.RawMessage{Topic: "kv@pod-123@llama-2-7b"}))
	assert.Equal(t, "fallback", adapter.ShardingKey(&kvevents.RawMessage{Topic: "fallback"}))
}

// TestSGLangParseMessage_Valid tests full message parsing through the SGLang adapter.
func TestSGLangParseMessage_Valid(t *testing.T) {
	adapter := NewSGLangAdapter()

	// SGLang format: 7 fields (no lora_name, no extra_keys)
	blockStoredEvent := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"GPU",
	}

	batch := []any{
		1234567890.0,
		[]any{blockStoredEvent},
		nil,
	}
	payload, err := msgpack.Marshal(batch)
	require.NoError(t, err)

	msg := &kvevents.RawMessage{
		Topic:    "kv@pod-1@llama-2-7b",
		Sequence: 42,
		Payload:  payload,
	}

	podID, modelName, eventBatch, err := adapter.ParseMessage(msg)
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
	assert.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
}

// TestSGLangParseMessage_InvalidPayload tests error handling for invalid msgpack data.
func TestSGLangParseMessage_InvalidPayload(t *testing.T) {
	adapter := NewSGLangAdapter()

	msg := &kvevents.RawMessage{
		Topic:   "kv@pod-1@model",
		Payload: []byte{0xFF, 0xFF, 0xFF},
	}

	_, _, _, err := adapter.ParseMessage(msg)
	assert.Error(t, err)
}

// TestSGLangBlockStored_FullFields tests decoding with all 9 fields (same as vLLM).
func TestSGLangBlockStored_FullFields(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		nil,
		nil,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err)
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_7Fields tests decoding with 7 fields (no lora_name, no extra_keys).
func TestSGLangBlockStored_7Fields(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{
		"BlockStored",
		[]any{uint64(300), uint64(301)},
		uint64(299),
		[]uint32{7, 8, 9},
		64,
		nil,   // lora_id
		"GPU", // medium
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err, "SGLang 7-field format should decode successfully")
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{300, 301}, blockStored.BlockHashes)
	assert.Equal(t, uint64(299), blockStored.ParentHash)
	assert.Equal(t, []uint32{7, 8, 9}, blockStored.Tokens)
	assert.Equal(t, "GPU", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName, "SGLang does not send lora_name")
	assert.Nil(t, blockStored.ExtraKeys, "SGLang does not send extra_keys")
}

// TestSGLangBlockStored_MinimalFields tests decoding with only the minimum required fields.
func TestSGLangBlockStored_MinimalFields(t *testing.T) {
	adapter := NewSGLangAdapter()

	// Only 5 fields: tag + block_hashes + parent + tokens + block_size
	event := []any{
		"BlockStored",
		[]any{uint64(400)},
		uint64(399),
		[]uint32{10, 11},
		128,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err, "minimal 5-field BlockStored should decode successfully")
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{400}, blockStored.BlockHashes)
	assert.Equal(t, uint64(399), blockStored.ParentHash)
	assert.Equal(t, []uint32{10, 11}, blockStored.Tokens)
	assert.Equal(t, 128, blockStored.BlockSize)
	assert.Equal(t, "", blockStored.DeviceTier, "medium should default to empty")
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_TooFewFields tests that fewer than minimum fields returns an error.
func TestSGLangBlockStored_TooFewFields(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{
		"BlockStored",
		[]any{uint64(500)},
		uint64(499),
		[]uint32{1},
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	_, err = decodeEvent(rawBytes, adapter.eventConverters)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "too few fields")
}

// TestSGLangBlockRemoved_FullFields tests decoding with all 3 fields.
func TestSGLangBlockRemoved_FullFields(t *testing.T) {
	adapter := NewSGLangAdapter()

	medium := "cpu"
	event := []any{
		"BlockRemoved",
		[]any{uint64(200), uint64(201), uint64(202)},
		&medium,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err)
	require.NotNil(t, result)

	blockRemoved, ok := result.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{200, 201, 202}, blockRemoved.BlockHashes)
	assert.Equal(t, "cpu", blockRemoved.DeviceTier)
}

// TestSGLangBlockRemoved_NoMedium tests decoding without the trailing medium field.
func TestSGLangBlockRemoved_NoMedium(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{
		"BlockRemoved",
		[]any{uint64(500), uint64(501)},
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err, "SGLang BlockRemoved without medium should decode successfully")
	require.NotNil(t, result)

	blockRemoved, ok := result.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{500, 501}, blockRemoved.BlockHashes)
	assert.Equal(t, "", blockRemoved.DeviceTier, "medium should default to empty")
}

// TestSGLangAllBlocksCleared tests decoding a valid AllBlocksCleared event.
func TestSGLangAllBlocksCleared(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{"AllBlocksCleared"}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err)
	require.NotNil(t, result)

	_, ok := result.(*kvevents.AllBlocksClearedEvent)
	require.True(t, ok, "expected AllBlocksClearedEvent")
}

// TestSGLangUnknownTag tests error handling for unknown event tags.
func TestSGLangUnknownTag(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{"UnknownEventType", "some", "data"}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	assert.Error(t, err)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "unknown event tag")
}

// sglangMapBatchHex is an EventBatch produced by msgspec with the KV event
// structs of current SGLang (KVCacheEvent with tag=True, omit_defaults=True and
// no array_like), so every event is a field-name map. It holds:
//
//	BlockStored(block_hashes=[-6917529027641081856, 8070450532247928832],
//	            parent_block_hash=1234567890123456789, token_ids=[1..8],
//	            block_size=4, lora_id=None, medium="GPU",
//	            cache_salt="salt", session_id="s1")
//	BlockRemoved(block_hashes=[8070450532247928832], medium="GPU")
//	AllBlocksCleared()
//
// with ts=1.5 and attn_dp_rank=0.
const sglangMapBatchHex = "93cb3ff80000000000009389a474797065ab426c6f636b53746f726564ac626c6f636b5f" +
	"68617368657392d3a000000000000000cf7000000000000000b1706172656e745f626c6f636b5f68617368cf" +
	"112210f47de98115a9746f6b656e5f696473980102030405060708aa626c6f636b5f73697a6504a76c6f7261" +
	"5f6964c0a66d656469756da3475055aa63616368655f73616c74a473616c74aa73657373696f6e5f6964a273" +
	"3183a474797065ac426c6f636b52656d6f766564ac626c6f636b5f68617368657391cf7000000000000000a6" +
	"6d656469756da347505581a474797065b0416c6c426c6f636b73436c656172656400"

// TestSGLangParseMessage_MapEncodedBatch tests decoding a batch published by
// SGLang versions that encode KV events as field-name maps.
func TestSGLangParseMessage_MapEncodedBatch(t *testing.T) {
	adapter := NewSGLangAdapter()

	payload, err := hex.DecodeString(sglangMapBatchHex)
	require.NoError(t, err)

	podID, modelName, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@qwen",
		Payload: payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "qwen", modelName)
	assert.InDelta(t, 1.5, eventBatch.Timestamp, 0)
	require.Len(t, eventBatch.Events, 3)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	// -6917529027641081856 as int64 reinterpreted as uint64.
	assert.Equal(t, []uint64{math.MaxUint64 - 6917529027641081855, 8070450532247928832}, blockStored.BlockHashes)
	assert.Equal(t, uint64(1234567890123456789), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3, 4, 5, 6, 7, 8}, blockStored.Tokens)
	assert.Equal(t, 4, blockStored.BlockSize)
	assert.Equal(t, "GPU", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)

	blockRemoved, ok := eventBatch.Events[1].(*kvevents.BlockRemovedEvent)
	require.True(t, ok, "expected BlockRemovedEvent")
	assert.Equal(t, []uint64{8070450532247928832}, blockRemoved.BlockHashes)
	assert.Equal(t, "GPU", blockRemoved.DeviceTier)

	_, ok = eventBatch.Events[2].(*kvevents.AllBlocksClearedEvent)
	assert.True(t, ok, "expected AllBlocksClearedEvent")
}

// TestSGLangParseMessage_MixedEncodings tests that array-encoded and
// map-encoded events can be decoded from the same batch.
func TestSGLangParseMessage_MixedEncodings(t *testing.T) {
	adapter := NewSGLangAdapter()

	arrayEvent, err := msgpack.Marshal([]any{"BlockRemoved", []any{uint64(100)}})
	require.NoError(t, err)
	mapEvent, err := msgpack.Marshal(map[string]any{
		"type":         "BlockRemoved",
		"block_hashes": []any{uint64(200)},
	})
	require.NoError(t, err)

	payload, err := msgpack.Marshal([]any{1.0, []msgpack.RawMessage{arrayEvent, mapEvent}, nil})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 2)

	first, ok := eventBatch.Events[0].(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100}, first.BlockHashes)
	second, ok := eventBatch.Events[1].(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{200}, second.BlockHashes)
}

// TestSGLangBlockStored_MapEncoded tests a map-encoded BlockStored event with
// all optional fields plus keys this adapter does not consume.
func TestSGLangBlockStored_MapEncoded(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{uint64(100), uint64(101)},
		"parent_block_hash": uint64(99),
		"token_ids":         []uint32{1, 2, 3},
		"block_size":        16,
		"lora_id":           7,
		"medium":            "CPU_PINNED",
		"lora_name":         "my-adapter",
		"cache_salt":        "salt",
		"session_id":        "s1",
		"ownership":         nil,
		"mm_routing_spans":  []any{[]any{[]any{0, 2, "img"}}},
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "CPU_PINNED", blockStored.DeviceTier)
	require.NotNil(t, blockStored.LoraID)
	assert.Equal(t, 7, *blockStored.LoraID)
	require.NotNil(t, blockStored.LoraName)
	assert.Equal(t, "my-adapter", *blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_MapEncodedNullParent tests a map-encoded BlockStored
// event for a root block (explicit null parent) with optional fields omitted.
func TestSGLangBlockStored_MapEncodedNullParent(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{uint64(100)},
		"parent_block_hash": nil,
		"token_ids":         []uint32{1, 2, 3, 4},
		"block_size":        4,
		"lora_id":           nil,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeEvent(rawBytes, adapter.eventConverters)
	require.NoError(t, err)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	assert.Equal(t, []uint64{100}, blockStored.BlockHashes)
	assert.Equal(t, uint64(0), blockStored.ParentHash)
	assert.Equal(t, "", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
}

// TestSGLangMapEncoded_MissingRequiredField tests that map-encoded events
// without a required field are rejected, like short array events.
func TestSGLangMapEncoded_MissingRequiredField(t *testing.T) {
	adapter := NewSGLangAdapter()

	tests := []struct {
		name    string
		event   map[string]any
		missing string
	}{
		{
			name: "BlockStored without token_ids",
			event: map[string]any{
				"type":              "BlockStored",
				"block_hashes":      []any{uint64(100)},
				"parent_block_hash": nil,
				"block_size":        16,
			},
			missing: "token_ids",
		},
		{
			name:    "BlockRemoved without block_hashes",
			event:   map[string]any{"type": "BlockRemoved", "medium": "GPU"},
			missing: "block_hashes",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rawBytes, err := msgpack.Marshal(tt.event)
			require.NoError(t, err)

			result, err := decodeEvent(rawBytes, adapter.eventConverters)
			require.Error(t, err)
			assert.Nil(t, result)
			assert.Contains(t, err.Error(), tt.missing)
		})
	}
}

// TestSGLangMapEncoded_BadTag tests map-encoded events with a missing or
// non-string tag.
func TestSGLangMapEncoded_BadTag(t *testing.T) {
	adapter := NewSGLangAdapter()

	tests := []struct {
		name    string
		event   map[string]any
		wantErr string
	}{
		{"missing tag", map[string]any{"block_hashes": []any{uint64(1)}}, "missing the \"type\" tag"},
		{"non-string tag", map[string]any{"type": 1}, "event tag is not a string"},
		{"unknown tag", map[string]any{"type": "UnknownEventType"}, "unknown event tag"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rawBytes, err := msgpack.Marshal(tt.event)
			require.NoError(t, err)

			result, err := decodeEvent(rawBytes, adapter.eventConverters)
			require.Error(t, err)
			assert.Nil(t, result)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}
