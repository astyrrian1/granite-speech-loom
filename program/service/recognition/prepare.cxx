// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Cold preparation for the Granite Speech 5.0 470M TurboCTC recognition
// service (ABI 1). Encodes weighted stage 0 (front end + conformer encoder +
// self-conditioned CTC + tied CTC head greedy argmax) and a tiny unweighted
// bookkeeping stage 1 used to finalize streams whose final audio tail added
// no new CTC frames. The `half_streaming` preparation option selects the
// continuing-input block-cached mode; default presets keep the cold
// full-context path.

#include "service.h"

struct RecognitionPrepareValue {
  long long request_capacity;
  long long batch_units;
  long long input_stride;
  long long conditioning_capacity;
  long long stream_stride;
  long long batch_input_capacity;
  long long output_capacity;
  long long feedback_capacity;
  long long input_frames;
  long long frame_limit;
  long long event_bytes;
  long long sample_rate;
  long long channels;
  long long event_capacity;
  int outputs;
  ConstBytes tokenizer;
  ConstBytes name;
  Bytes model_state;
  Bytes initial_conditioning;
};

struct JsonMembersValue {
  Bytes records;
  int type;
  long long count;
};

[[loom::import("prepare")]] int stage(ConstBytes root, long long tag);
[[loom::import("prepare")]] int source_scope(ConstBytes scope);
[[loom::import("prepare")]] void parameter(int stage, int binding, int input,
                                           int source, ConstBytes policy);
[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("json")]] JsonMembersValue members(ConstBytes json);

using ByteView = loom::type::view<loom::type::shape<loom::type::dynamic>,
                                  const unsigned char>;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static int load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return static_cast<int>(loom::view::load(view, at));
}

static int byte_at(ConstBytes buffer, long long position) {
  return load_byte(byte_view(buffer), position);
}

static long long read_i64(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long lo = 0;
  unsigned long long hi = 0;
  int shift = 0;
  for (int i = 0; i < 4; i = i + 1) {
    unsigned long long byte =
        static_cast<unsigned long long>(byte_at(buffer, offset + i));
    lo = lo | (byte << shift);
    shift = shift + 8;
  }
  shift = 0;
  for (int i = 4; i < 8; i = i + 1) {
    unsigned long long byte =
        static_cast<unsigned long long>(byte_at(buffer, offset + i));
    hi = hi | (byte << shift);
    shift = shift + 8;
  }
  unsigned long long bits = lo | (hi << 32);
  return static_cast<long long>(bits);
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

static bool key_equals(ConstBytes options, long long offset, long long length,
                       const char* name) {
  long long expected = 0;
  while (name[expected] != 0) expected = expected + 1;
  if (length != expected) return false;
  for (long long i = 0; i < length; i = i + 1) {
    int literal = static_cast<int>(static_cast<unsigned char>(name[i]));
    if (byte_at(options, offset + i) != literal) return false;
  }
  return true;
}

// Prepared options are source-owned JSON. `half_streaming` is the only
// accepted option; an empty object keeps the cold full-context path.
static bool parse_half_streaming(ConstBytes options) {
  JsonMembersValue parsed = members(options);
  check_valid(parsed.type == 2,
              loom::buffer::constant(
                  "Granite Speech options must be a JSON object"));
  long long count = parsed.count;
  check_valid(count >= 0 && count <= 16,
              loom::buffer::constant(
                  "Granite Speech options exceed the accepted option count"));
  ConstBytes records = as_const(parsed.records);
  long long records_bytes = byte_length(records);
  check_valid(records_bytes == count * 40,
              loom::buffer::constant(
                  "Granite Speech option member records are malformed"));
  bool half_streaming = false;
  for (long long i = 0; i < count; i = i + 1) {
    long long base = i * 40;
    long long key_offset = read_i64(records, base);
    long long key_length = read_i64(records, base + 8);
    long long value_offset = read_i64(records, base + 16);
    long long value_length = read_i64(records, base + 24);
    long long type = read_i64(records, base + 32);
    long long options_bytes = byte_length(options);
    check_valid(key_offset >= 0 && key_length >= 0 &&
                    key_offset <= options_bytes &&
                    key_length <= options_bytes - key_offset &&
                    value_offset >= 0 && value_length >= 0 &&
                    value_offset <= options_bytes &&
                    value_length <= options_bytes - value_offset,
                loom::buffer::constant(
                    "Granite Speech option member exceeds options extent"));
    if (key_equals(options, key_offset, key_length, "half_streaming")) {
      check_valid(type == 4 || type == 5,
                  loom::buffer::constant(
                      "Granite Speech half_streaming option must be boolean"));
      half_streaming = type == 4;
    } else {
      check_valid(false,
                  loom::buffer::constant(
                      "Granite Speech supports only the half_streaming "
                      "option"));
    }
  }
  return half_streaming;
}

[[loom::symbol("recognition_prepare_v1")]]
RecognitionPrepareValue recognition_prepare_v1(ConstBytes directory,
                                               ConstBytes options) {
  (void)directory;
  int c0 = 0;
  bool half_streaming = parse_half_streaming(options);
  ConstBytes encode_root =
      loom::buffer::root(loom::buffer::constant("granite_encode"));
  ConstBytes finalize_root =
      loom::buffer::root(loom::buffer::constant("granite_finalize"));
  int encode_stage = stage(encode_root, 0);
  int finalize_stage = stage(finalize_root, 1);

  ConstBytes model_scope =
      loom::buffer::root(loom::buffer::constant("model"));
  int model_source = source_scope(model_scope);
  ConstBytes policy =
      loom::buffer::root(loom::buffer::constant("weights.loom"));
  parameter(encode_stage, c0, c0, model_source, policy);
  parameter(finalize_stage, c0, c0, model_source, policy);

  auto* model_state_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(
          Offset{kModelStateBytes});
  Bytes model_state = loom::buffer::root(model_state_storage);
  loom::buffer::fill(0, model_state, Offset{0}, Offset{kModelStateBytes});
  auto stage_view = loom::buffer::view<kModelStateWords>(
      loom::buffer::cast<int>(model_state), {});
  loom::view::store(encode_stage, stage_view, Index{0});
  loom::view::store(finalize_stage, stage_view, Index{1});
  loom::view::store(half_streaming ? 1 : 0, stage_view, Index{2});

  auto* initial_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(Offset{16});
  Bytes initial_conditioning = loom::buffer::root(initial_storage);
  loom::buffer::fill(0, initial_conditioning, Offset{0}, Offset{16});

  ConstBytes tokenizer = loom::buffer::root(loom::buffer::constant("text"));
  ConstBytes name = loom::buffer::root(
      loom::buffer::constant("granite-speech-5-0-470m-turboctc"));

  return {
      1,                                        // request_capacity
      1,                                        // batch_units
      64,                                       // input_stride
      16,                                       // conditioning_capacity
      64,                                       // stream_stride (unused state)
      static_cast<long long>(kWorkBytes) + 128, // batch_input_capacity
      static_cast<long long>(kOutputCapacityBytes),   // output_capacity
      static_cast<long long>(kFeedbackCapacityBytes), // feedback_capacity
      half_streaming ? kStreamBlockSamples : kMaxSamples, // input_frames
      kMaxSamples,                              // frame_limit
      kEventBytes,                              // event_bytes
      16000,                                    // sample_rate
      1,                                        // channels
      1,                                        // event_capacity
      1,                                        // outputs: transcript only
      tokenizer,
      name,
      model_state,
      initial_conditioning,
  };
}
