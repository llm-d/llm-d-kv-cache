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
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvevents"
)

const (
	// Common event type tags shared across engine adapters.
	eventTagBlockStored      = "BlockStored"
	eventTagBlockRemoved     = "BlockRemoved"
	eventTagAllBlocksCleared = "AllBlocksCleared"

	// mapEventTagKey is the key holding the event tag in map-encoded events.
	mapEventTagKey = "type"
)

// isMsgpackMap reports whether b starts with a msgpack map header
// (fixmap, map16 or map32).
func isMsgpackMap(b []byte) bool {
	if len(b) == 0 {
		return false
	}
	c := b[0]
	return (c >= 0x80 && c <= 0x8f) || c == 0xde || c == 0xdf
}

// checkRequiredMapKeys returns an error if a map-encoded event lacks any of
// the given keys. It is the map counterpart of a minimum array length check.
func checkRequiredMapKeys(rawEventBytes []byte, eventName string, required []string) error {
	var fields map[string]any
	if err := msgpack.Unmarshal(rawEventBytes, &fields); err != nil {
		return fmt.Errorf("failed to decode %s event: %w", eventName, err)
	}
	for _, key := range required {
		if _, exists := fields[key]; !exists {
			return fmt.Errorf("%s event is missing required field %q", eventName, key)
		}
	}
	return nil
}

// parseTopic extracts pod ID and model name from the topic format "kv@<pod-id>@<model-name>".
//
//nolint:gocritic // unnamedResult: named returns conflict with nonamedreturns linter
func parseTopic(topic string) (string, string) {
	topicParts := strings.Split(topic, "@")
	if len(topicParts) == 3 {
		return topicParts[1], topicParts[2]
	}
	return topic, ""
}

// getHashAsUint64 converts engine hash formats (uint64, int64, or []byte) to uint64.
// This handles both legacy uint64 hashes and new []byte hashes by taking
// the last 8 bytes and interpreting them as a big-endian integer.
func getHashAsUint64(raw any) (uint64, error) {
	switch val := raw.(type) {
	case uint64:
		return val, nil
	case int64:
		// msgpack can decode small integers as int64
		//nolint:gosec // int64 to uint64 conversion is safe here
		return uint64(val), nil
	case []byte:
		if len(val) == 0 {
			return 0, fmt.Errorf("hash byte slice is empty")
		}
		if len(val) >= 8 {
			return binary.BigEndian.Uint64(val[len(val)-8:]), nil
		}
		padded := make([]byte, 8)
		copy(padded[8-len(val):], val)
		return binary.BigEndian.Uint64(padded), nil
	default:
		return 0, fmt.Errorf("unsupported hash type: %T", val)
	}
}

// decodeEvent decodes a single msgpack event, extracts the tag, and dispatches to the appropriate converter.
// The event may be a positional array with the tag at index 0, or a field-name
// map with the tag under the "type" key (msgspec tag=True without array_like).
// Used by SGLang adapter. The vLLM adapter uses its own single-pass []any decoder.
func decodeEvent(
	rawEventBytes []byte,
	converters map[string]func([]byte) (kvevents.GenericEvent, error),
) (kvevents.GenericEvent, error) {
	var taggedUnion any
	if err := msgpack.Unmarshal(rawEventBytes, &taggedUnion); err != nil {
		return nil, fmt.Errorf("failed to decode tagged union: %w", err)
	}

	var rawTag any
	switch ev := taggedUnion.(type) {
	case []any:
		if len(ev) < 1 {
			return nil, fmt.Errorf("malformed tagged union: no tag")
		}
		rawTag = ev[0]
	case map[string]any:
		t, exists := ev[mapEventTagKey]
		if !exists {
			return nil, fmt.Errorf("map-encoded event is missing the %q tag", mapEventTagKey)
		}
		rawTag = t
	default:
		return nil, fmt.Errorf("event is neither an array nor a map: %T", taggedUnion)
	}

	tag, ok := rawTag.(string)
	if !ok {
		return nil, fmt.Errorf("event tag is not a string: %T", rawTag)
	}

	converter, exists := converters[tag]
	if !exists {
		return nil, fmt.Errorf("unknown event tag: %s", tag)
	}

	return converter(rawEventBytes)
}

// convertBlockHashes converts raw hash values to uint64 slice.
func convertBlockHashes(rawHashes []any) ([]uint64, error) {
	blockHashes := make([]uint64, 0, len(rawHashes))
	for _, rawHash := range rawHashes {
		hash, err := getHashAsUint64(rawHash)
		if err != nil {
			return nil, fmt.Errorf("failed to parse block hash: %w", err)
		}
		blockHashes = append(blockHashes, hash)
	}
	return blockHashes, nil
}

// convertExtraKeys converts raw extra_keys to typed slice.
func convertExtraKeys(rawExtraKeys []any) ([][]any, error) {
	if rawExtraKeys == nil {
		return nil, nil
	}
	extraKeys := make([][]any, 0, len(rawExtraKeys))
	for i, rawKey := range rawExtraKeys {
		if rawKey == nil {
			extraKeys = append(extraKeys, nil)
		} else if keySlice, ok := rawKey.([]any); ok {
			extraKeys = append(extraKeys, keySlice)
		} else {
			return nil, fmt.Errorf("extra_keys[%d] has invalid type %T, expected []any or nil", i, rawKey)
		}
	}
	return extraKeys, nil
}
