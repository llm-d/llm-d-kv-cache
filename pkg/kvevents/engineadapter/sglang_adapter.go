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
	"errors"
	"fmt"

	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvevents"
)

const (
	// Expected field counts for SGLang msgpack array structs.
	// SGLang uses the same positional wire format as vLLM but may omit trailing optional fields
	// via omit_defaults=True in msgspec.
	// See: sglang/srt/disaggregation/kv_events.py (BlockStored, BlockRemoved classes).
	sglangBlockStoredFieldCount  = 9 // tag + block_hashes + parent + tokens + block_size + lora_id + medium + lora_name + extra_keys
	sglangBlockRemovedFieldCount = 3 // tag + block_hashes + medium

	// Minimum required fields (excluding trailing optional ones).
	sglangBlockStoredMinFields  = 5 // tag + block_hashes + parent + tokens + block_size
	sglangBlockRemovedMinFields = 2 // tag + block_hashes
)

// Required keys of map-encoded events, matching the minimum array fields above.
var (
	sglangBlockStoredRequiredKeys  = []string{"block_hashes", "parent_block_hash", "token_ids", "block_size"}
	sglangBlockRemovedRequiredKeys = []string{"block_hashes"}
)

// SGLangAdapter implements the kvevents.EngineAdapter interface for SGLang engines.
// Older SGLang versions publish positional msgpack arrays (array_like=True) and
// may omit trailing optional fields. Newer versions publish each event as a
// field-name map with the tag under "type". Both encodings are accepted.
type SGLangAdapter struct {
	eventConverters map[string]func([]byte) (kvevents.GenericEvent, error)
}

// NewSGLangAdapter creates a new SGLang adapter.
func NewSGLangAdapter() *SGLangAdapter {
	adapter := &SGLangAdapter{}

	adapter.eventConverters = map[string]func([]byte) (kvevents.GenericEvent, error){
		eventTagBlockStored:      adapter.convertBlockStoredEvent,
		eventTagBlockRemoved:     adapter.convertBlockRemovedEvent,
		eventTagAllBlocksCleared: adapter.convertAllBlocksClearedEvent,
	}

	return adapter
}

// ShardingKey extracts the pod-id segment from a SGLang raw message topic.
// Expected topic format: "kv@<pod-id>@<model-name>" (same as vLLM).
func (s *SGLangAdapter) ShardingKey(msg *kvevents.RawMessage) string {
	podID, _ := parseTopic(msg.Topic)
	return podID
}

// ParseMessage parses a raw transport message into domain data.
// It extracts pod identity and model name from the topic,
// and decodes the msgpack payload into an EventBatch.
//
//nolint:gocritic // unnamedResult: named returns conflict with nonamedreturns linter
func (s *SGLangAdapter) ParseMessage(msg *kvevents.RawMessage) (string, string, kvevents.EventBatch, error) {
	podID, modelName := parseTopic(msg.Topic)

	var batch msgpackSGLangEventBatch
	if err := msgpack.Unmarshal(msg.Payload, &batch); err != nil {
		return "", "", kvevents.EventBatch{}, fmt.Errorf("failed to decode SGLang event batch: %w", err)
	}

	genericEvents := make([]kvevents.GenericEvent, 0, len(batch.Events))
	for _, rawEventBytes := range batch.Events {
		genericEvent, err := decodeEvent(rawEventBytes, s.eventConverters)
		if errors.Is(err, errOwnedByOtherBackend) {
			// Published by a storage backend this consumer does not know.
			continue
		}
		if err != nil {
			return "", "", kvevents.EventBatch{}, fmt.Errorf("failed to decode SGLang event: %w", err)
		}
		genericEvents = append(genericEvents, genericEvent)
	}

	eventBatch := kvevents.EventBatch{
		Timestamp: batch.TS,
		Events:    genericEvents,
	}

	return podID, modelName, eventBatch, nil
}

// SGLang msgpack event structures.
// Array-encoded events are decoded positionally; map-encoded events are
// decoded by the field names in the msgpack tags. Unknown map keys (for
// example "type", "cache_salt" or "session_id") are ignored.
type msgpackSGLangEventBatch struct {
	_                struct{} `msgpack:",array"`
	TS               float64
	Events           []msgpack.RawMessage
	DataParallelRank *int `msgpack:",omitempty"`
}

type msgpackSGLangBlockStoredEvent struct {
	_               struct{} `msgpack:",array"`
	Tag             string   `msgpack:"type"`
	BlockHashes     []any    `msgpack:"block_hashes"`
	ParentBlockHash any      `msgpack:"parent_block_hash"`
	TokenIds        []uint32 `msgpack:"token_ids"`
	BlockSize       int      `msgpack:"block_size"`
	LoraID          *int     `msgpack:"lora_id,omitempty"`
	Medium          *string  `msgpack:"medium,omitempty"`
	LoraName        *string  `msgpack:"lora_name,omitempty"`
	ExtraKeys       []any    `msgpack:"extra_keys,omitempty"`
}

type msgpackSGLangBlockRemovedEvent struct {
	_           struct{} `msgpack:",array"`
	Tag         string   `msgpack:"type"`
	BlockHashes []any    `msgpack:"block_hashes"`
	Medium      *string  `msgpack:"medium,omitempty"`
}

// sglangEventOwnership holds the ownership field of a map-encoded BlockStored
// or BlockRemoved event. SGLang leaves it unset (or null) for blocks in its own
// GPU/host memory; a publishing storage backend names itself there, and
// consumers that do not know that owner must skip the event.
type sglangEventOwnership struct {
	Ownership *string `msgpack:"ownership"`
}

// errOwnedByOtherBackend marks an event ParseMessage skips because a storage
// backend published it.
var errOwnedByOtherBackend = errors.New("event is owned by a storage backend")

// ownedByOtherBackend reports whether a map-encoded event names an owner. The
// adapter knows no storage backends, so every such event is skipped. Array
// encodings predate the field and are never owned.
func ownedByOtherBackend(rawEventBytes []byte, eventName string) (bool, error) {
	var owner sglangEventOwnership
	if err := msgpack.Unmarshal(rawEventBytes, &owner); err != nil {
		return false, fmt.Errorf("failed to decode %s ownership: %w", eventName, err)
	}
	return owner.Ownership != nil, nil
}

// padFields pads a msgpack array to the expected field count with nil values.
// Returns the original bytes if already at the expected length, avoiding unnecessary re-marshal overhead.
func padFields(rawEventBytes []byte, fields []any, expectedCount int) ([]byte, error) {
	if len(fields) >= expectedCount {
		return rawEventBytes, nil
	}
	for len(fields) < expectedCount {
		fields = append(fields, nil)
	}
	paddedBytes, err := msgpack.Marshal(fields)
	if err != nil {
		return nil, fmt.Errorf("failed to re-marshal padded event: %w", err)
	}
	return paddedBytes, nil
}

// prepareArrayEvent validates the length of an array-encoded event and pads
// missing trailing optional fields with nil so it matches the fixed-size struct.
func prepareArrayEvent(rawEventBytes []byte, eventName string, minFields, fieldCount int) ([]byte, error) {
	var fields []any
	if err := msgpack.Unmarshal(rawEventBytes, &fields); err != nil {
		return nil, fmt.Errorf("failed to decode %s event: %w", eventName, err)
	}

	if len(fields) < minFields {
		return nil, fmt.Errorf("%s event has too few fields: %d (minimum %d)", eventName, len(fields), minFields)
	}

	return padFields(rawEventBytes, fields, fieldCount)
}

// convertBlockStoredEvent decodes and converts a BlockStored event to a generic event.
// Handles SGLang's shorter arrays by padding missing trailing optional fields with nil,
// and map-encoded events by decoding fields by name. It returns errOwnedByOtherBackend
// for a map-encoded event owned by a storage backend, which ParseMessage drops.
func (s *SGLangAdapter) convertBlockStoredEvent(rawEventBytes []byte) (kvevents.GenericEvent, error) {
	eventBytes := rawEventBytes
	if isMsgpackMap(rawEventBytes) {
		if err := checkRequiredMapKeys(rawEventBytes, eventTagBlockStored, sglangBlockStoredRequiredKeys); err != nil {
			return nil, err
		}
		owned, err := ownedByOtherBackend(rawEventBytes, eventTagBlockStored)
		if err != nil {
			return nil, err
		}
		if owned {
			return nil, errOwnedByOtherBackend
		}
	} else {
		var err error
		eventBytes, err = prepareArrayEvent(rawEventBytes, eventTagBlockStored,
			sglangBlockStoredMinFields, sglangBlockStoredFieldCount)
		if err != nil {
			return nil, err
		}
	}

	var event msgpackSGLangBlockStoredEvent
	if err := msgpack.Unmarshal(eventBytes, &event); err != nil {
		return nil, fmt.Errorf("failed to decode BlockStored event: %w", err)
	}

	deviceTier := ""
	if event.Medium != nil {
		deviceTier = *event.Medium
	}

	blockHashes, err := convertBlockHashes(event.BlockHashes)
	if err != nil {
		return nil, err
	}

	var parentHash uint64
	if event.ParentBlockHash != nil {
		hash, err := getHashAsUint64(event.ParentBlockHash)
		if err != nil {
			return nil, fmt.Errorf("failed to parse parent hash: %w", err)
		}
		parentHash = hash
	}

	extraKeys, err := convertExtraKeys(event.ExtraKeys)
	if err != nil {
		return nil, err
	}

	return &kvevents.BlockStoredEvent{
		BlockHashes: blockHashes,
		Tokens:      event.TokenIds,
		ParentHash:  parentHash,
		BlockSize:   event.BlockSize,
		DeviceTier:  deviceTier,
		LoraID:      event.LoraID,
		LoraName:    event.LoraName,
		ExtraKeys:   extraKeys,
	}, nil
}

// convertBlockRemovedEvent decodes and converts a BlockRemoved event to a generic event.
// Handles SGLang's shorter arrays by padding missing trailing optional fields with nil,
// and map-encoded events by decoding fields by name. It returns errOwnedByOtherBackend
// for a map-encoded event owned by a storage backend, which ParseMessage drops.
func (s *SGLangAdapter) convertBlockRemovedEvent(rawEventBytes []byte) (kvevents.GenericEvent, error) {
	eventBytes := rawEventBytes
	if isMsgpackMap(rawEventBytes) {
		if err := checkRequiredMapKeys(rawEventBytes, eventTagBlockRemoved, sglangBlockRemovedRequiredKeys); err != nil {
			return nil, err
		}
		owned, err := ownedByOtherBackend(rawEventBytes, eventTagBlockRemoved)
		if err != nil {
			return nil, err
		}
		if owned {
			return nil, errOwnedByOtherBackend
		}
	} else {
		var err error
		eventBytes, err = prepareArrayEvent(rawEventBytes, eventTagBlockRemoved,
			sglangBlockRemovedMinFields, sglangBlockRemovedFieldCount)
		if err != nil {
			return nil, err
		}
	}

	var event msgpackSGLangBlockRemovedEvent
	if err := msgpack.Unmarshal(eventBytes, &event); err != nil {
		return nil, fmt.Errorf("failed to decode BlockRemoved event: %w", err)
	}

	deviceTier := ""
	if event.Medium != nil {
		deviceTier = *event.Medium
	}

	blockHashes, err := convertBlockHashes(event.BlockHashes)
	if err != nil {
		return nil, err
	}

	return &kvevents.BlockRemovedEvent{
		BlockHashes: blockHashes,
		DeviceTier:  deviceTier,
	}, nil
}

// convertAllBlocksClearedEvent converts an AllBlocksCleared event.
func (s *SGLangAdapter) convertAllBlocksClearedEvent(_ []byte) (kvevents.GenericEvent, error) {
	return &kvevents.AllBlocksClearedEvent{}, nil
}
