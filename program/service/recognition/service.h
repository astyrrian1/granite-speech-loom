// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Granite Speech 5.0 470M TurboCTC recognition-service host state
// layout and stage names (ABI 1).

#ifndef GRANITE_SPEECH_LOOM_SERVICE_H_
#define GRANITE_SPEECH_LOOM_SERVICE_H_

#include "../../model/model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/object.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

// --- Request state layout -------------------------------------------------

inline constexpr long long kStateHeaderWords = 64;
inline constexpr long long kStateHeaderBytes = kStateHeaderWords * 4;
// Accumulated greedy CTC frame ids for half-streaming mode (one i32 per
// encoder frame, blank token 0 included; collapse happens only at finalize).
inline constexpr long long kStateTokensOffset = kStateHeaderBytes;
inline constexpr long long kStateBytes =
    kStateTokensOffset + kMaxOutputTokens * 4;

enum StateWord {
  kStatePhase = 0,
  kStateSampleCount = 1,
  kStateEffSamples = 2,
  kStateMelFrames = 3,
  kStatePaddedMel = 4,
  kStateSeqT = 5,
  kStateSeqT0 = 6,
  kStateSeqT1 = 7,
  kStateStage = 8,
  kStateRevision = 9,
  kStateTotalFrames = 10,
  kStatePendingConsumed = 11,
  kStateMode = 12,
  kStateFinalizeStage = 13,
  kStateTokensWritten = 14,
  kStatePendingStage = 15,
  kStatePendingFinal = 16,
  kStateEofSeen = 17,
};

enum RequestPhase {
  kPhaseWaitEncode = 0,
  kPhaseComplete = 1,
};

enum RequestMode {
  kModeCold = 0,
  kModeHalfStreaming = 1,
};

// --- Model state layout ---------------------------------------------------

inline constexpr long long kModelStateWords = 8;
inline constexpr long long kModelStateBytes = kModelStateWords * 4;

struct [[loom::import("hal", "buffer")]] HalBuffer;
using HalBufferPtr = loom::ptr<HalBuffer>;

struct EncodeResult {
  Bytes tokens;
  long long count;
};

struct DecodeResult {
  Bytes text;
  long long bytes;
};

#endif  // GRANITE_SPEECH_LOOM_SERVICE_H_
