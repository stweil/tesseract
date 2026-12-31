///////////////////////////////////////////////////////////////////////
// File:        neurallines.cpp
// Description: Text line detection with a small convolutional network.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
///////////////////////////////////////////////////////////////////////

// The network is a small U-Net which was trained to mark the core of each
// text line of a page: the area of the line, shrunk at all sides so that
// neighbouring lines do not touch. The connected components of that mask
// are the lines. The page is looked at twice: a first time at a fixed small
// size only to learn how tall its lines are, and a second time scaled so
// that a line has the height the network was trained with.
//
// File format of the weights (all values little endian):
//   8 bytes  "TessNLin"
//   uint32   version (1 or 2)
//   float32  height of a text line in the input of the network, in pixels
//   uint32   number of convolutions (18)
//   for each convolution:
//     uint32   output channels, input channels, kernel size (1 or 3),
//              step (1 or 2), ReLU (0 or 1)
//     float32  weights [output][input][ky][kx], with batch normalization
//              folded in
//     float32  bias [output]
//   only in version 2, which can also run with 8 bit integers:
//     uint32   number of convolutions
//     float32  for each convolution the value which the largest integer
//              stands for in its output (0 if no ReLU follows)

#include "neurallines.h"

#include "intsimdmatrix.h"
#include "matrix.h"   // for GENERIC_2D_ARRAY
#include "serialis.h" // for TFile
#include "tprintf.h"

#include <allheaders.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

namespace tesseract {

// Largest number of channels and convolutions which a file may ask for.
const uint32_t kMaxChannels = 4096;
const uint32_t kNumLayers = 18;
// Number of convolutions of the branch for images, which may follow.
const uint32_t kNumImageLayers = 4;
// The branch for images starts at the output of this convolution.
const int kImageInput = 9;
// The size of the input of the network is a multiple of this.
const int kSizeUnit = 16;
// The first pass looks at the page with its longer side scaled to half of
// this many pixels at most.
const float kFirstPassSize = 4000.0f;
// The second pass looks at the page with a scale in this range.
const float kMinScale = 0.1f;
const float kMaxScale = 1.5f;
// The hatching of a picture gives many short and thin components in the
// first pass. A page has such scraps if half of the length of all components
// belongs to components which are more than this many times as thick as the
// median of all.
const float kScrapThickness = 2.0f;
// The second pass enlarges the page more than the first one did only if the
// components of the first pass are together at least this many widths of the
// page long.
const float kMinFirstPassLength = 1.0f;
// The core of a line in the training data is this thick, in line heights.
const float kCoreThickness = 0.4f;
// The core was shrunk by these parts of its thickness at top and bottom, and
// at each end.
const float kGrowVertical = 0.75f;
const float kGrowHorizontal = 1.25f;
// Smallest area in pixels and width of a component which is a line.
const int kMinArea = 6;
const int kMinWidth = 2;
// An image is where the branch for images says so with at least this
// probability.
const float kImageThreshold = 0.98f;
// An image is at least this many line heights wide and high, and it fills at
// least this part of its bounding box.
const float kMinImageSize = 4.0f;
const float kMinImageFill = 0.5f;
// The box of an image grows by at most this many line heights on each side.
const float kImageGrowth = 1.5f;
// A box of an image at the edge of the page is removed if more than this part
// of its pixels is dark.
const float kMaxEdgeImageDark = 0.6f;
// Distance in pixels of the points of the edges of a line.
const int kPointStep = 24;
// Two lines side by side are one line if the white gap between their text is
// narrower than this, in line heights.
const float kJoinGap = 0.3f;
// Lines which are further apart than this, in line heights, are not joined.
const float kJoinDistance = 1.0f;
// Lines up to this distance, in line heights, show where a column of a table
// ends and the next one starts.
const float kColumnDistance = 3.0f;
// A column goes on in the rows which are at most this many line heights
// above or below, where a line ends or starts at most kColumnShift line
// heights to the left or right.
const float kColumnRows = 2.7f;
const float kColumnShift = 0.6f;
// A vertical rule is dark in at least this part of its rows, and a pixel of
// it is darker than the paper by at least this part of the contrast. A
// horizontal rule is dark in the same part of its columns.
const float kRuleFill = 0.85f;
const float kRuleContrast = 0.25f;
// A horizontal rule between two lines may lean, so it is looked for in pieces
// of this many line heights of the width which the lines share. Its rows in
// two neighbouring pieces differ by at most kRuleShift line heights or
// kRuleShiftPixels pixels.
const float kRulePiece = 4.0f;
const float kRuleShift = 0.15f;
const float kRuleShiftPixels = 3.0f;
// A line which is narrower than this part of a line above or below it is a
// piece of a row for that line, not a column.
const float kColumnPart = 0.25f;
// A line which is at least this many times as wide as it is high tells the
// slope of the text.
const float kSlopeWidth = 10.0f;
// A line which is at least this part of the image wide and does not touch
// the left or right edge of the image is a line of the page itself. With
// fewer than kMinBodyLines of them no line is dropped at the edges.
const float kBodyLineWidth = 0.12f;
const size_t kMinBodyLines = 10;
// A line touches the left or right edge of the image if it ends at most this
// part of the image width, or kEdgePixels pixels, from it.
const float kEdgeTouch = 0.002f;
const float kEdgePixels = 4.0f;
// A line lies beside the page if it reaches at most this many line heights
// into it.
const float kBodySlack = 0.5f;
// A strip of the neighbouring page has at least this many lines which touch
// the edge of the image and are at least kStripLineWidth times as wide as
// high.
const int kMinStripLines = 3;
const float kStripLineWidth = 1.5f;
// Nothing is dropped on a side where the page itself starts further than
// this part of the image width from the edge.
const float kMaxStripWidth = 0.2f;
// A line inside an image is a scrap of the picture and not text if it is
// shorter than this many heights of a text line and than this part of the
// width of the image.
const float kMinPictureLine = 3.0f;
const float kMinPictureLinePart = 0.1f;
// Such a short line is still text if a wider line which is no such scrap lies
// directly above or below it, as the last word of a text in a framed
// advertisement does. The gap between both is less than this part of the
// height of the wider line then,
const float kPictureTextGap = 0.75f;
// their boxes overlap by less than this part of that height,
const float kPictureTextOverlap = 0.3f;
// and the lower one of both is at least this part of the higher one.
const float kPictureTextHeight = 0.6f;
// A line shows through from the other side of the leaf and is not text of
// the page if its contrast is less than this part of the contrast of the
// text of the page.
const float kFaintLine = 0.4f;
// Text and paper differ by at least this many grey levels.
const int kMinContrast = 40;
// The network works on bands of this many rows of the scaled page, with a
// margin of rows of the neighbouring bands as context. Both are multiples of
// kSizeUnit. A margin of 4 line heights changes very few lines.
const int kBandRows = 768;
const int kBandMargin = 64;
// More lines than this are not put into blocks: the tables for that would be
// too large.
const size_t kMaxOrderedLines = 20000;

void NeuralPlanes::Resize(int channels, int height, int width) {
  channels_ = channels;
  height_ = height;
  width_ = width;
  stride_ = static_cast<size_t>(width) + 2;
  data_.assign(static_cast<size_t>(channels) * (height + 2) * stride_, 0.0f);
}

// Tells the compiler that nothing else points to the same memory, which
// lets it use SIMD instructions for the loops.
#if defined(_MSC_VER)
#  define TESS_RESTRICT __restrict
#else
#  define TESS_RESTRICT __restrict__
#endif

// Adds the weighted sum of three neighbours of the input row to up to four
// output rows. p points to the left neighbour of the first pixel.
static void AddRow3(const float *TESS_RESTRICT p, int width, int step,
                    int num_out, const float *const *weights,
                    float *const *outs) {
  if (num_out == 4 && step == 1) {
    const float *w0 = weights[0], *w1 = weights[1], *w2 = weights[2],
                *w3 = weights[3];
    float *TESS_RESTRICT a0 = outs[0];
    float *TESS_RESTRICT a1 = outs[1];
    float *TESS_RESTRICT a2 = outs[2];
    float *TESS_RESTRICT a3 = outs[3];
    const float w00 = w0[0], w01 = w0[1], w02 = w0[2];
    const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
    const float w20 = w2[0], w21 = w2[1], w22 = w2[2];
    const float w30 = w3[0], w31 = w3[1], w32 = w3[2];
#pragma omp simd
    for (int x = 0; x < width; ++x) {
      const float v0 = p[x], v1 = p[x + 1], v2 = p[x + 2];
      a0[x] += w00 * v0 + w01 * v1 + w02 * v2;
      a1[x] += w10 * v0 + w11 * v1 + w12 * v2;
      a2[x] += w20 * v0 + w21 * v1 + w22 * v2;
      a3[x] += w30 * v0 + w31 * v1 + w32 * v2;
    }
    return;
  }
  for (int k = 0; k < num_out; ++k) {
    const float w0 = weights[k][0], w1 = weights[k][1], w2 = weights[k][2];
    float *TESS_RESTRICT a = outs[k];
#pragma omp simd
    for (int x = 0; x < width; ++x) {
      const float *q = p + static_cast<size_t>(x) * step;
      a[x] += w0 * q[0] + w1 * q[1] + w2 * q[2];
    }
  }
}

void NeuralConv::Forward(const std::vector<const NeuralPlanes *> &inputs,
                         NeuralPlanes *output) const {
  const int in_height = inputs[0]->height();
  const int in_width = inputs[0]->width();
  const int height = (in_height - 1) / stride + 1;
  const int width = (in_width - 1) / stride + 1;
  output->Resize(out_channels, height, width);
  const int ksq = kernel * kernel;
  const int kBlock = 4;
  for (int y = 0; y < height; ++y) {
    for (int oc = 0; oc < out_channels; oc += kBlock) {
      const int num_out = std::min(kBlock, out_channels - oc);
      float *outs[kBlock];
      const float *wts[kBlock];
      for (int k = 0; k < num_out; ++k) {
        outs[k] = output->Row(oc + k, y);
        std::fill(outs[k], outs[k] + width, bias[oc + k]);
      }
      int ic_base = 0;
      for (const NeuralPlanes *input : inputs) {
        for (int ic = 0; ic < input->channels(); ++ic) {
          const size_t w_index = static_cast<size_t>(ic_base + ic) * ksq;
          if (kernel == 3) {
            for (int ky = 0; ky < 3; ++ky) {
              const float *p = input->Row(ic, y * stride + ky - 1) - 1;
              for (int k = 0; k < num_out; ++k) {
                wts[k] =
                    &weights[static_cast<size_t>(oc + k) * in_channels * ksq +
                             w_index + ky * 3];
              }
              AddRow3(p, width, stride, num_out, wts, outs);
            }
          } else {
            const float *TESS_RESTRICT p = input->Row(ic, y * stride);
            for (int k = 0; k < num_out; ++k) {
              const float w =
                  weights[static_cast<size_t>(oc + k) * in_channels + w_index];
              float *TESS_RESTRICT a = outs[k];
#pragma omp simd
              for (int x = 0; x < width; ++x) {
                a[x] += w * p[static_cast<size_t>(x) * stride];
              }
            }
          }
        }
        ic_base += input->channels();
      }
      if (relu) {
        for (int k = 0; k < num_out; ++k) {
          float *TESS_RESTRICT a = outs[k];
#pragma omp simd
          for (int x = 0; x < width; ++x) {
            a[x] = a[x] > 0.0f ? a[x] : 0.0f;
          }
        }
      }
    }
  }
}

void NeuralUpsample2(const NeuralPlanes &input, NeuralPlanes *output) {
  const int height = input.height();
  const int width = input.width();
  output->Resize(input.channels(), height * 2, width * 2);
  std::vector<float> mixed(width);
  for (int c = 0; c < input.channels(); ++c) {
    for (int oy = 0; oy < height * 2; ++oy) {
      // Output pixel oy has its centre at (oy + 0.5) / 2 - 0.5 of the input.
      const int iy = oy / 2;
      const int r0 = (oy & 1) ? iy : std::max(iy - 1, 0);
      const int r1 = (oy & 1) ? std::min(iy + 1, height - 1) : iy;
      const float f0 = (oy & 1) ? 0.75f : 0.25f;
      const float f1 = 1.0f - f0;
      const float *TESS_RESTRICT p0 = input.Row(c, r0);
      const float *TESS_RESTRICT p1 = input.Row(c, r1);
      float *TESS_RESTRICT m = mixed.data();
      for (int x = 0; x < width; ++x) {
        m[x] = f0 * p0[x] + f1 * p1[x];
      }
      float *TESS_RESTRICT out = output->Row(c, oy);
      for (int x = 0; x < width; ++x) {
        const float left = m[std::max(x - 1, 0)];
        const float right = m[std::min(x + 1, width - 1)];
        out[2 * x] = 0.25f * left + 0.75f * m[x];
        out[2 * x + 1] = 0.75f * m[x] + 0.25f * right;
      }
    }
  }
}

void NeuralBytes::Resize(int channels, int height, int width) {
  channels_ = channels;
  height_ = height;
  width_ = width;
  stride_ = static_cast<size_t>(width) + 2;
  data_.assign(static_cast<size_t>(channels) * (height + 2) * stride_, 0);
}

// Returns the integer for a value in steps: 0 to 127.
static inline int8_t ToByte(float value) {
  return value >= INT8_MAX ? INT8_MAX
         : value > 0.0f    ? static_cast<int8_t>(value + 0.5f)
                           : 0;
}

void NeuralIntConv::Init(const NeuralConv &conv,
                         const std::vector<float> &in_steps, float out_step) {
  out_channels_ = conv.out_channels;
  in_channels_ = conv.in_channels;
  kernel_ = conv.kernel;
  stride_ = conv.stride;
  relu_ = conv.relu;
  const int ksq = kernel_ * kernel_;
  const int num_in = ksq * in_channels_;
  const float unit = relu_ ? out_step : 1.0f;
  GENERIC_2D_ARRAY<int8_t> w(out_channels_, num_in + 1, 0);
  scales_.assign(out_channels_, 0);
  bias_.resize(out_channels_);
  weights_.clear();
  std::vector<float> row(num_in);
  for (int oc = 0; oc < out_channels_; ++oc) {
    // The weights times the steps of their inputs give the sum for integer
    // inputs. Each output has its own scale for them.
    float max_abs = 0.0f;
    for (int ic = 0; ic < in_channels_; ++ic) {
      const float *src =
          &conv.weights[(static_cast<size_t>(oc) * in_channels_ + ic) * ksq];
      for (int k = 0; k < ksq; ++k) {
        const float value = src[k] * in_steps[ic];
        row[k * in_channels_ + ic] = value;
        max_abs = std::max(max_abs, std::fabs(value));
      }
    }
    const float scale = max_abs > 0.0f ? max_abs / INT8_MAX : 1.0f;
    for (int j = 0; j < num_in; ++j) {
      w[oc][j] = static_cast<int8_t>(std::lround(row[j] / scale));
    }
    weights_.insert(weights_.end(), w[oc], w[oc] + num_in + 1);
    scales_[oc] = scale / unit;
    bias_[oc] = conv.bias[oc] / unit;
  }
  shaped_weights_.clear();
  simd_ = IntSimdMatrix::intSimdMatrix;
  if (simd_ != nullptr && simd_->matrixDotVectorFunction != nullptr) {
    int32_t rounded_num_out = 0;
    simd_->Init(w, shaped_weights_, rounded_num_out);
    scales_.resize(rounded_num_out, 0);
  } else {
    simd_ = nullptr;
  }
}

void NeuralIntConv::Forward(const NeuralBytes &input, NeuralBytes *bytes,
                            NeuralPlanes *planes) const {
  const int height = (input.height() - 1) / stride_ + 1;
  const int width = (input.width() - 1) / stride_ + 1;
  if (relu_) {
    bytes->Resize(out_channels_, height, width);
  } else {
    planes->Resize(out_channels_, height, width);
  }
  const int num_in = kernel_ * kernel_ * in_channels_;
  const size_t row_bytes = static_cast<size_t>(kernel_) * in_channels_;
  // The inputs of one output pixel. The functions for the dot products read
  // whole groups of inputs, so there are zeros behind them.
  std::vector<int8_t> u(IntSimdMatrix::Roundup(num_in, 128) + 128, 0);
  std::vector<TFloat> v(scales_.size() + 16);
  // SIMDDetect::Update() can select other functions after Init.
  const bool use_simd =
      simd_ != nullptr && simd_ == IntSimdMatrix::intSimdMatrix;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (kernel_ == 3) {
        for (int ky = 0; ky < 3; ++ky) {
          memcpy(u.data() + ky * row_bytes,
                 input.Pixel(y * stride_ + ky - 1, x * stride_ - 1), row_bytes);
        }
      } else {
        memcpy(u.data(), input.Pixel(y * stride_, x * stride_), row_bytes);
      }
      if (use_simd) {
        simd_->matrixDotVectorFunction(out_channels_, num_in + 1,
                                       shaped_weights_.data(), scales_.data(),
                                       u.data(), v.data());
      } else {
        for (int oc = 0; oc < out_channels_; ++oc) {
          const int8_t *w = &weights_[static_cast<size_t>(oc) * (num_in + 1)];
          int total = 0;
          for (int j = 0; j < num_in; ++j) {
            total += w[j] * u[j];
          }
          v[oc] = total * scales_[oc];
        }
      }
      if (relu_) {
        int8_t *out = bytes->Pixel(y, x);
        for (int oc = 0; oc < out_channels_; ++oc) {
          out[oc] = ToByte(static_cast<float>(v[oc]) + bias_[oc]);
        }
      } else {
        for (int oc = 0; oc < out_channels_; ++oc) {
          planes->Row(oc, y)[x] = static_cast<float>(v[oc]) + bias_[oc];
        }
      }
    }
  }
}

void NeuralQuantize(const NeuralPlanes &input, float step,
                    NeuralBytes *output) {
  const int channels = input.channels();
  output->Resize(channels, input.height(), input.width());
  const float factor = 1.0f / step;
  for (int c = 0; c < channels; ++c) {
    for (int y = 0; y < input.height(); ++y) {
      const float *row = input.Row(c, y);
      int8_t *out = output->Pixel(y, 0) + c;
      for (int x = 0; x < input.width(); ++x) {
        out[static_cast<size_t>(x) * channels] = ToByte(row[x] * factor);
      }
    }
  }
}

void NeuralUpsampleBytes2(const NeuralBytes &input, const NeuralBytes *skip,
                          NeuralBytes *output) {
  const int height = input.height();
  const int width = input.width();
  const int channels = input.channels();
  const int skip_channels = skip != nullptr ? skip->channels() : 0;
  output->Resize(channels + skip_channels, height * 2, width * 2);
  // Two rows mixed, times 4. See NeuralUpsample2.
  std::vector<int16_t> mixed(static_cast<size_t>(width) * channels);
  for (int oy = 0; oy < height * 2; ++oy) {
    const int iy = oy / 2;
    const int r0 = (oy & 1) ? iy : std::max(iy - 1, 0);
    const int r1 = (oy & 1) ? std::min(iy + 1, height - 1) : iy;
    const int f0 = (oy & 1) ? 3 : 1;
    const int f1 = 4 - f0;
    const int8_t *TESS_RESTRICT p0 = input.Pixel(r0, 0);
    const int8_t *TESS_RESTRICT p1 = input.Pixel(r1, 0);
    int16_t *TESS_RESTRICT m = mixed.data();
    for (size_t i = 0; i < mixed.size(); ++i) {
      m[i] = static_cast<int16_t>(f0 * p0[i] + f1 * p1[i]);
    }
    for (int x = 0; x < width; ++x) {
      const int16_t *left =
          m + static_cast<size_t>(std::max(x - 1, 0)) * channels;
      const int16_t *mid = m + static_cast<size_t>(x) * channels;
      const int16_t *right =
          m + static_cast<size_t>(std::min(x + 1, width - 1)) * channels;
      int8_t *TESS_RESTRICT out0 = output->Pixel(oy, 2 * x);
      int8_t *TESS_RESTRICT out1 = output->Pixel(oy, 2 * x + 1);
      for (int c = 0; c < channels; ++c) {
        out0[c] = static_cast<int8_t>((left[c] + 3 * mid[c] + 8) >> 4);
        out1[c] = static_cast<int8_t>((3 * mid[c] + right[c] + 8) >> 4);
      }
      if (skip != nullptr) {
        memcpy(out0 + channels, skip->Pixel(oy, 2 * x), skip_channels);
        memcpy(out1 + channels, skip->Pixel(oy, 2 * x + 1), skip_channels);
      }
    }
  }
}

// Reads count values of 4 bytes and swaps them on big endian machines.
static bool ReadWords(TFile *fp, void *data, size_t count) {
  if (fp->FRead(data, 4, count) != count) {
    return false;
  }
  const uint32_t one = 1;
  if (*reinterpret_cast<const unsigned char *>(&one) == 0) {
    auto *bytes = static_cast<unsigned char *>(data);
    for (size_t i = 0; i < count; ++i, bytes += 4) {
      std::swap(bytes[0], bytes[3]);
      std::swap(bytes[1], bytes[2]);
    }
  }
  return true;
}

// Reads the weights of a convolution which the file has as 8 bit integers:
// a factor for each output, then the integers. A weight is its integer times
// the factor of its output.
static bool ReadByteWeights(TFile *fp, NeuralConv *conv) {
  std::vector<float> factors(conv->out_channels);
  std::vector<int8_t> bytes(conv->weights.size());
  if (!ReadWords(fp, factors.data(), factors.size()) ||
      fp->FRead(bytes.data(), 1, bytes.size()) != bytes.size()) {
    return false;
  }
  const size_t num_in = bytes.size() / factors.size();
  for (size_t oc = 0; oc < factors.size(); ++oc) {
    if (!std::isfinite(factors[oc])) {
      return false;
    }
    for (size_t j = oc * num_in; j < (oc + 1) * num_in; ++j) {
      conv->weights[j] = bytes[j] * factors[oc];
    }
  }
  return true;
}

bool NeuralLineNet::Load(const std::string &filename) {
  layers_.clear();
  TFile fp;
  if (!fp.Open(filename.c_str(), nullptr)) {
    tprintf("Error: cannot open the line detection model %s\n",
            filename.c_str());
    return false;
  }
  char magic[8];
  uint32_t version = 0;
  uint32_t num_layers = 0;
  float line_height = 0.0f;
  std::vector<NeuralConv> layers;
  // Version 2 has the scales for 8 bit integers after the convolutions.
  // Version 3 may have them too, and its weights are 8 bit integers.
  std::vector<float> full_scales;
  bool ok =
      fp.FRead(magic, 1, 8) == 8 && memcmp(magic, "TessNLin", 8) == 0 &&
      ReadWords(&fp, &version, 1) && version >= 1 && version <= 3 &&
      ReadWords(&fp, &line_height, 1) && ReadWords(&fp, &num_layers, 1) &&
      (num_layers == kNumLayers || num_layers == kNumLayers + kNumImageLayers);
  for (uint32_t i = 0; ok && i < num_layers; ++i) {
    uint32_t head[5];
    ok = ReadWords(&fp, head, 5) && head[0] >= 1 && head[0] <= kMaxChannels &&
         head[1] >= 1 && head[1] <= kMaxChannels &&
         (head[2] == 1 || head[2] == 3) && (head[3] == 1 || head[3] == 2) &&
         head[4] <= 1;
    if (!ok) {
      break;
    }
    NeuralConv conv;
    conv.out_channels = head[0];
    conv.in_channels = head[1];
    conv.kernel = head[2];
    conv.stride = head[3];
    conv.relu = head[4] != 0;
    conv.weights.resize(static_cast<size_t>(head[0]) * head[1] * head[2] *
                        head[2]);
    conv.bias.resize(head[0]);
    ok = (version == 3
              ? ReadByteWeights(&fp, &conv)
              : ReadWords(&fp, conv.weights.data(), conv.weights.size())) &&
         ReadWords(&fp, conv.bias.data(), conv.bias.size());
    layers.push_back(std::move(conv));
  }
  if (ok && version >= 2) {
    uint32_t count = 0;
    ok = ReadWords(&fp, &count, 1) &&
         (count == num_layers || (count == 0 && version == 3));
    if (ok && count > 0) {
      full_scales.resize(count);
      ok = ReadWords(&fp, full_scales.data(), count);
    }
  }
  if (!ok || !SetLayers(std::move(layers), line_height, full_scales)) {
    tprintf(
        "Error: %s is not a line detection model which this version can use\n",
        filename.c_str());
    return false;
  }
  return true;
}

bool NeuralLineNet::SetLayers(std::vector<NeuralConv> &&layers,
                              float line_height,
                              const std::vector<float> &full_scales) {
  layers_ = std::move(layers);
  line_height_ = line_height;
  if (!CheckLayers() || !MakeIntLayers(full_scales)) {
    layers_.clear();
    int_layers_.clear();
    use_int_ = false;
    return false;
  }
  return true;
}

bool NeuralLineNet::MakeIntLayers(const std::vector<float> &full_scales) {
  int_layers_.clear();
  use_int_ = false;
  if (full_scales.empty()) {
    return true;
  }
  if (full_scales.size() != layers_.size()) {
    return false;
  }
  // Value of a step of the integers of the output of each layer.
  std::vector<float> steps(layers_.size(), 0.0f);
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (layers_[i].relu) {
      if (!(full_scales[i] > 0.0f) || !std::isfinite(full_scales[i])) {
        return false;
      }
      steps[i] = full_scales[i] / INT8_MAX;
    }
  }
  first_step_ = steps[0];
  int_layers_.resize(layers_.size());
  for (size_t i = 1; i < layers_.size(); ++i) {
    // The layers which give the input: see ForwardBand.
    std::vector<int> sources;
    if (i == 10) {
      sources = {9, 6};
    } else if (i == 12) {
      sources = {11, 3};
    } else if (i == 14) {
      sources = {13, 1};
    } else if (i == kNumLayers) {
      sources = {kImageInput};
    } else {
      sources = {static_cast<int>(i) - 1};
    }
    std::vector<float> in_steps;
    for (int source : sources) {
      in_steps.insert(in_steps.end(), layers_[source].out_channels,
                      steps[source]);
    }
    int_layers_[i].Init(layers_[i], in_steps, steps[i]);
  }
  return true;
}

bool NeuralLineNet::finds_images() const {
  return layers_.size() == kNumLayers + kNumImageLayers;
}

bool NeuralLineNet::CheckLayers() const {
  if ((layers_.size() != kNumLayers &&
       layers_.size() != kNumLayers + kNumImageLayers) ||
      !(line_height_ >= 4.0f && line_height_ <= 256.0f)) {
    return false;
  }
  // Index of the first convolution of each stage, and the last of the stages
  // of the way down, which is also the input of the way up.
  const int down[4] = {0, 2, 4, 7};
  const int skip[4] = {1, 3, 6, 9};
  const int up[3] = {10, 12, 14};
  for (size_t i = 0; i < layers_.size(); ++i) {
    const NeuralConv &conv = layers_[i];
    const bool first_down =
        std::find(down, down + 4, static_cast<int>(i)) != down + 4;
    // The last convolution for the lines and the last one for the images.
    const bool last = i + 1 == kNumLayers || i + 1 == layers_.size();
    if (conv.stride != (first_down ? 2 : 1) || conv.kernel != (last ? 1 : 3) ||
        conv.relu == last ||
        conv.weights.size() != static_cast<size_t>(conv.out_channels) *
                                   conv.in_channels * conv.kernel *
                                   conv.kernel ||
        conv.bias.size() != static_cast<size_t>(conv.out_channels)) {
      return false;
    }
    int in_channels = i == 0 ? 1 : layers_[i - 1].out_channels;
    if (i == kNumLayers) {
      in_channels = layers_[kImageInput].out_channels;
    }
    for (int s = 0; s < 3; ++s) {
      if (static_cast<int>(i) == up[s]) {
        // Input: the stage below, enlarged, and the stage of the same size.
        in_channels += layers_[skip[2 - s]].out_channels;
      }
    }
    if (conv.in_channels != in_channels) {
      return false;
    }
  }
  for (const NeuralConv *conv : {&layers_[kNumLayers - 1], &layers_.back()}) {
    for (float w : conv->weights) {
      if (!std::isfinite(w)) {
        return false;
      }
    }
  }
  return !finds_images() || layers_.back().out_channels == 1;
}

// Number of squares of kNeuralImageCell pixels which cover size pixels.
static int ImageCells(int size) {
  return (size + kNeuralImageCell - 1) / kNeuralImageCell;
}

void NeuralLineNet::Forward(const float *image, int height, int width,
                            float threshold, std::vector<uint8_t> *mask,
                            std::vector<uint8_t> *image_mask) const {
  mask->resize(static_cast<size_t>(height) * width);
  const int cells = ImageCells(width);
  // Where the values for the images go, or nullptr if there are none.
  uint8_t *image_cells = nullptr;
  if (image_mask != nullptr) {
    image_mask->resize(
        finds_images() ? static_cast<size_t>(ImageCells(height)) * cells : 0);
    if (!image_mask->empty()) {
      image_cells = image_mask->data();
    }
  }
  if (height <= kBandRows + 2 * kBandMargin) {
    ForwardBand(image, height, width, threshold, mask->data(), image_cells);
    return;
  }
  // Work on bands of rows, each with some rows of its neighbours as context,
  // so that the memory which is needed does not grow with the height. The
  // bands start at multiples of kNeuralImageCell.
  std::vector<uint8_t> band_mask, band_image_mask;
  for (int y0 = 0; y0 < height; y0 += kBandRows) {
    const int top = std::max(0, y0 - kBandMargin);
    const int bottom = std::min(height, y0 + kBandRows + kBandMargin);
    band_mask.resize(static_cast<size_t>(bottom - top) * width);
    if (image_cells != nullptr) {
      band_image_mask.resize(static_cast<size_t>(ImageCells(bottom - top)) *
                             cells);
    }
    ForwardBand(image + static_cast<size_t>(top) * width, bottom - top, width,
                threshold, band_mask.data(),
                image_cells != nullptr ? band_image_mask.data() : nullptr);
    const int end = std::min(height, y0 + kBandRows);
    std::copy(band_mask.begin() + static_cast<size_t>(y0 - top) * width,
              band_mask.begin() + static_cast<size_t>(end - top) * width,
              mask->begin() + static_cast<size_t>(y0) * width);
    if (image_cells != nullptr) {
      const size_t first = (y0 - top) / kNeuralImageCell;
      const size_t last = ImageCells(end - top);
      std::copy(
          band_image_mask.begin() + first * cells,
          band_image_mask.begin() + last * cells,
          image_cells + static_cast<size_t>(y0 / kNeuralImageCell) * cells);
    }
  }
}

// Sets the mask of the images from the output of the branch for images:
// sigmoid(v) > kImageThreshold.
static void WriteImageMask(const NeuralPlanes &values, int height, int width,
                           uint8_t *image_mask) {
  const float image_limit =
      std::log(kImageThreshold / (1.0f - kImageThreshold));
  const int cell_rows = ImageCells(height);
  const int cell_cols = ImageCells(width);
  for (int y = 0; y < cell_rows; ++y) {
    const float *row = values.Row(0, y);
    uint8_t *m = image_mask + static_cast<size_t>(y) * cell_cols;
    for (int x = 0; x < cell_cols; ++x) {
      m[x] = row[x] > image_limit;
    }
  }
}

// Sets the mask of the lines from the output of the last convolution, which
// has half the size. The first output is the line core.
// sigmoid(v) > threshold.
static void WriteLineMask(const NeuralPlanes &values, int height, int width,
                          float threshold, uint8_t *mask) {
  NeuralPlanes big;
  NeuralUpsample2(values, &big);
  const float t = std::min(std::max(threshold, 1e-6f), 1.0f - 1e-6f);
  const float limit = std::log(t / (1.0f - t));
  for (int y = 0; y < height; ++y) {
    const float *row = big.Row(0, y);
    uint8_t *m = mask + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      m[x] = row[x] > limit;
    }
  }
}

void NeuralLineNet::ForwardBandInt(const NeuralPlanes &first, int height,
                                   int width, float threshold, uint8_t *mask,
                                   uint8_t *image_mask) const {
  const std::vector<NeuralIntConv> &conv = int_layers_;
  NeuralBytes tmp, tmp2, a, b, c, d, big;
  NeuralPlanes values;
  NeuralQuantize(first, first_step_, &tmp);
  conv[1].Forward(tmp, &a, nullptr);
  conv[2].Forward(a, &tmp, nullptr);
  conv[3].Forward(tmp, &b, nullptr);
  conv[4].Forward(b, &tmp, nullptr);
  conv[5].Forward(tmp, &tmp2, nullptr);
  conv[6].Forward(tmp2, &c, nullptr);
  conv[7].Forward(c, &tmp, nullptr);
  conv[8].Forward(tmp, &tmp2, nullptr);
  conv[9].Forward(tmp2, &d, nullptr);
  if (image_mask != nullptr) {
    conv[kNumLayers].Forward(d, &tmp, nullptr);
    conv[kNumLayers + 1].Forward(tmp, &tmp2, nullptr);
    conv[kNumLayers + 2].Forward(tmp2, &tmp, nullptr);
    conv[kNumLayers + 3].Forward(tmp, nullptr, &values);
    WriteImageMask(values, height, width, image_mask);
  }
  NeuralUpsampleBytes2(d, &c, &big);
  conv[10].Forward(big, &tmp, nullptr);
  conv[11].Forward(tmp, &c, nullptr);
  NeuralUpsampleBytes2(c, &b, &big);
  conv[12].Forward(big, &tmp, nullptr);
  conv[13].Forward(tmp, &b, nullptr);
  NeuralUpsampleBytes2(b, &a, &big);
  conv[14].Forward(big, &tmp, nullptr);
  conv[15].Forward(tmp, &a, nullptr);
  conv[16].Forward(a, &tmp, nullptr);
  conv[17].Forward(tmp, nullptr, &values);
  WriteLineMask(values, height, width, threshold, mask);
}

void NeuralLineNet::ForwardBand(const float *image, int height, int width,
                                float threshold, uint8_t *mask,
                                uint8_t *image_mask) const {
  // The size must be a multiple of kSizeUnit: repeat the last row and column.
  const int padded_height = (height + kSizeUnit - 1) / kSizeUnit * kSizeUnit;
  const int padded_width = (width + kSizeUnit - 1) / kSizeUnit * kSizeUnit;
  NeuralPlanes input(1, padded_height, padded_width);
  for (int y = 0; y < padded_height; ++y) {
    const float *src =
        image + static_cast<size_t>(std::min(y, height - 1)) * width;
    float *dest = input.Row(0, y);
    std::copy(src, src + width, dest);
    std::fill(dest + width, dest + padded_width, src[width - 1]);
  }
  NeuralPlanes tmp, tmp2, a, b, c, d, big;
  layers_[0].Forward({&input}, &tmp);
  input.Resize(0, 0, 0);
  if (use_int_) {
    ForwardBandInt(tmp, height, width, threshold, mask, image_mask);
    return;
  }
  layers_[1].Forward({&tmp}, &a);
  layers_[2].Forward({&a}, &tmp);
  layers_[3].Forward({&tmp}, &b);
  layers_[4].Forward({&b}, &tmp);
  layers_[5].Forward({&tmp}, &tmp2);
  layers_[6].Forward({&tmp2}, &c);
  layers_[7].Forward({&c}, &tmp);
  layers_[8].Forward({&tmp}, &tmp2);
  layers_[9].Forward({&tmp2}, &d);
  if (image_mask != nullptr) {
    // The branch for images: sigmoid(v) > kImageThreshold.
    NeuralPlanes image_tmp, image_tmp2;
    layers_[kNumLayers].Forward({&d}, &image_tmp);
    layers_[kNumLayers + 1].Forward({&image_tmp}, &image_tmp2);
    layers_[kNumLayers + 2].Forward({&image_tmp2}, &image_tmp);
    layers_[kNumLayers + 3].Forward({&image_tmp}, &image_tmp2);
    WriteImageMask(image_tmp2, height, width, image_mask);
  }
  NeuralUpsample2(d, &big);
  d.Resize(0, 0, 0);
  layers_[10].Forward({&big, &c}, &tmp);
  layers_[11].Forward({&tmp}, &c);
  NeuralUpsample2(c, &big);
  c.Resize(0, 0, 0);
  layers_[12].Forward({&big, &b}, &tmp);
  layers_[13].Forward({&tmp}, &b);
  NeuralUpsample2(b, &big);
  b.Resize(0, 0, 0);
  layers_[14].Forward({&big, &a}, &tmp);
  big.Resize(0, 0, 0);
  layers_[15].Forward({&tmp}, &a);
  layers_[16].Forward({&a}, &tmp);
  a.Resize(0, 0, 0);
  layers_[17].Forward({&tmp}, &tmp2);
  tmp.Resize(0, 0, 0);
  WriteLineMask(tmp2, height, width, threshold, mask);
}

namespace {

struct Run {
  int y, start, end; // end is outside
  int label;
};

int FindRoot(std::vector<int> &parent, int i) {
  while (parent[i] != i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

} // namespace

void NeuralFindComponents(const std::vector<uint8_t> &mask, int height,
                          int width, std::vector<NeuralComponent> *components) {
  components->clear();
  std::vector<Run> runs;
  std::vector<int> parent;
  size_t prev_begin = 0, prev_end = 0;
  for (int y = 0; y < height; ++y) {
    const uint8_t *row = &mask[static_cast<size_t>(y) * width];
    const size_t row_begin = runs.size();
    size_t p = prev_begin;
    for (int x = 0; x < width;) {
      if (!row[x]) {
        ++x;
        continue;
      }
      int end = x + 1;
      while (end < width && row[end]) {
        ++end;
      }
      int label = -1;
      // Runs of the row above which share a column with this run.
      while (p < prev_end && runs[p].end <= x) {
        ++p;
      }
      for (size_t q = p; q < prev_end && runs[q].start < end; ++q) {
        const int other = FindRoot(parent, runs[q].label);
        if (label < 0) {
          label = other;
        } else if (other != label) {
          // The older label stays: it has the first pixel in reading order.
          const int low = std::min(label, other);
          parent[std::max(label, other)] = low;
          label = low;
        }
      }
      if (label < 0) {
        label = parent.size();
        parent.push_back(label);
      }
      runs.push_back({y, x, end, label});
      x = end;
    }
    prev_begin = row_begin;
    prev_end = runs.size();
  }
  // Number the components in the order of their first pixel.
  std::vector<int> index(parent.size(), -1);
  for (Run &run : runs) {
    const int root = FindRoot(parent, run.label);
    if (index[root] < 0) {
      index[root] = components->size();
      components->emplace_back();
      NeuralComponent &comp = components->back();
      comp.left = run.start;
      comp.right = run.end;
      comp.top = run.y;
      comp.bottom = run.y + 1;
    }
    run.label = index[root];
    NeuralComponent &comp = (*components)[run.label];
    comp.left = std::min(comp.left, run.start);
    comp.right = std::max(comp.right, run.end);
    comp.bottom = run.y + 1;
    comp.area += run.end - run.start;
  }
  for (NeuralComponent &comp : *components) {
    comp.col_top.assign(comp.right - comp.left,
                        std::numeric_limits<int>::max());
    comp.col_bottom.assign(comp.right - comp.left, -1);
  }
  for (const Run &run : runs) {
    NeuralComponent &comp = (*components)[run.label];
    for (int x = run.start; x < run.end; ++x) {
      int &top = comp.col_top[x - comp.left];
      top = std::min(top, run.y);
      comp.col_bottom[x - comp.left] = run.y + 1;
    }
  }
}

namespace {

template <typename T>
T Median(std::vector<T> values) {
  if (values.empty()) {
    return T();
  }
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}

// A square table of flags.
class Flags {
public:
  explicit Flags(size_t n) : n_(n), data_(n * n, 0) {}
  uint8_t &operator()(size_t a, size_t b) {
    return data_[a * n_ + b];
  }
  uint8_t operator()(size_t a, size_t b) const {
    return data_[a * n_ + b];
  }

private:
  size_t n_;
  std::vector<uint8_t> data_;
};

// Puts the blocks, which are lists of lines, into reading order with the two
// rules of Breuel ("High performance document layout analysis", 2003) and a
// topological sort: a block comes before another one if it lies above it and
// overlaps it horizontally, or if it lies to the left of it and no block lies
// between them which is as wide as both.
std::vector<int> OrderBlocks(const std::vector<std::vector<int>> &blocks,
                             const std::vector<NeuralLine> &lines,
                             float line_height) {
  const size_t m = blocks.size();
  std::vector<float> x0(m), x1(m), y0(m), y1(m), width(m);
  for (size_t i = 0; i < m; ++i) {
    x0[i] = y0[i] = std::numeric_limits<float>::max();
    x1[i] = y1[i] = std::numeric_limits<float>::lowest();
    for (int k : blocks[i]) {
      x0[i] = std::min(x0[i], lines[k].left);
      x1[i] = std::max(x1[i], lines[k].right);
      y0[i] = std::min(y0[i], lines[k].top);
      y1[i] = std::max(y1[i], lines[k].bottom);
    }
    width[i] = x1[i] - x0[i];
  }
  Flags overlap(m), above(m), before(m);
  const float tolerance = 0.3f * line_height;
  for (size_t a = 0; a < m; ++a) {
    for (size_t b = 0; b < m; ++b) {
      const float min_width = std::min(width[a], width[b]);
      overlap(a, b) =
          std::min(x1[a], x1[b]) - std::max(x0[a], x0[b]) > 0.1f * min_width;
      // a ends above the start of b, and both overlap.
      above(a, b) = overlap(a, b) && y1[a] <= y0[b] + tolerance;
    }
  }
  std::vector<int> indegree(m, 0);
  for (size_t a = 0; a < m; ++a) {
    for (size_t b = 0; b < m; ++b) {
      if (a == b) {
        continue;
      }
      bool edge = overlap(a, b) && y0[a] < y0[b];
      if (!edge && !overlap(a, b) &&
          x1[a] <= x0[b] + 0.1f * std::min(width[a], width[b])) {
        // a is left of b: unless a block lies below one and above the other.
        bool between = false;
        for (size_t c = 0; c < m && !between; ++c) {
          between =
              (above(a, c) && above(c, b)) || (above(b, c) && above(c, a));
        }
        edge = !between;
      }
      before(a, b) = edge;
      indegree[b] += edge;
    }
  }
  std::vector<uint8_t> done(m, 0);
  std::vector<int> order;
  order.reserve(m);
  auto column = [&](size_t i) {
    return std::nearbyint(x0[i] / (4.0f * line_height));
  };
  for (size_t step = 0; step < m; ++step) {
    bool any_ready = false;
    for (size_t i = 0; i < m && !any_ready; ++i) {
      any_ready = !done[i] && indegree[i] == 0;
    }
    // If the rules contradict each other, all blocks which are left may come.
    auto ready = [&](size_t i) {
      return !done[i] && (indegree[i] == 0 || !any_ready);
    };
    int best = -1;
    if (order.empty()) {
      for (size_t i = 0; i < m; ++i) {
        if (ready(i) &&
            (best < 0 || y0[i] + 1e-3f * x0[i] < y0[best] + 1e-3f * x0[best])) {
          best = i;
        }
      }
    } else {
      // Go on below the last block if possible, else with the leftmost block.
      const size_t last = order.back();
      for (size_t i = 0; i < m; ++i) {
        if (ready(i) && overlap(last, i) && y0[i] >= y0[last] &&
            (best < 0 || y0[i] < y0[best])) {
          best = i;
        }
      }
      if (best < 0) {
        for (size_t i = 0; i < m; ++i) {
          if (ready(i) && (best < 0 || column(i) < column(best) ||
                           (column(i) == column(best) && y0[i] < y0[best]))) {
            best = i;
          }
        }
      }
    }
    done[best] = 1;
    order.push_back(best);
    for (size_t b = 0; b < m; ++b) {
      indegree[b] -= before(best, b);
    }
  }
  return order;
}

} // namespace

// The baseline follows the lower edge of a line, and with this weight its
// upper edge, which evens out some of the steps of the mask.
const float kNeuralUpperEdgeWeight = 0.25f;
// Number of neighbours on each side which smooth a point of the baseline.
const int kNeuralBaselineSmooth = 2;
// Distance in line heights by which the baseline may miss a point which it
// leaves out.
const float kNeuralBaselineTolerance = 0.05f;

std::vector<std::pair<float, float>> NeuralBaseline(const NeuralLine &line,
                                                    float drop) {
  std::vector<std::pair<float, float>> result;
  // The first and the last point were moved outwards along the x axis, which
  // makes a line that is not level look more level than it is: they are left
  // out if enough points remain.
  const int num_points = static_cast<int>(line.x.size());
  const int skip = num_points >= 4 ? 1 : 0;
  const int n = num_points - 2 * skip;
  if (n < 1) {
    return result;
  }
  std::vector<double> xs(n), ys(n);
  double height = 0.0;
  for (int k = 0; k < n; ++k) {
    const double upper = line.upper[k + skip];
    const double lower = line.lower[k + skip];
    xs[k] = line.x[k + skip];
    ys[k] = lower - drop;
    height += lower - upper;
  }
  height /= n;
  for (int k = 0; k < n; ++k) {
    const double part = line.lower[k + skip] - line.upper[k + skip];
    ys[k] -= kNeuralUpperEdgeWeight * (part - height);
  }
  // Each point is moved onto the straight line through it and its
  // neighbours, which takes out the steps of the mask.
  std::vector<double> smooth(n);
  for (int k = 0; k < n; ++k) {
    const int first = std::max(0, k - kNeuralBaselineSmooth);
    const int last = std::min(n - 1, k + kNeuralBaselineSmooth);
    const int count = last - first + 1;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = first; i <= last; ++i) {
      sx += xs[i];
      sy += ys[i];
      sxx += xs[i] * xs[i];
      sxy += xs[i] * ys[i];
    }
    const double denominator = count * sxx - sx * sx;
    const double slope =
        denominator > 0.0 ? (count * sxy - sx * sy) / denominator : 0.0;
    smooth[k] = (sy + slope * (count * xs[k] - sx)) / count;
  }
  // Only those points are kept which the line between their neighbours
  // would miss.
  std::vector<bool> keep(n, false);
  keep[0] = keep[n - 1] = true;
  std::vector<std::pair<int, int>> spans;
  spans.emplace_back(0, n - 1);
  const double tolerance = kNeuralBaselineTolerance * height;
  while (!spans.empty()) {
    const int first = spans.back().first;
    const int last = spans.back().second;
    spans.pop_back();
    int worst = -1;
    double worst_miss = tolerance;
    for (int i = first + 1; i < last; ++i) {
      const double y = smooth[first] + (smooth[last] - smooth[first]) *
                                           (xs[i] - xs[first]) /
                                           (xs[last] - xs[first]);
      const double miss = std::fabs(smooth[i] - y);
      if (miss > worst_miss) {
        worst_miss = miss;
        worst = i;
      }
    }
    if (worst >= 0) {
      keep[worst] = true;
      spans.emplace_back(first, worst);
      spans.emplace_back(worst, last);
    }
  }
  for (int k = 0; k < n; ++k) {
    if (keep[k]) {
      result.emplace_back(static_cast<float>(xs[k]),
                          static_cast<float>(smooth[k]));
    }
  }
  return result;
}

static int DarkLevel(Pix *grey);

// A line as a straight band: a point in the middle of the line, the slope of
// the band and how far the edges of the line reach above (negative) and below
// the straight line through that point.
struct LineBand {
  float x = 0.0f;
  float y = 0.0f;
  float slope = 0.0f;
  float above = 0.0f;
  float below = 0.0f;
};

// Sets the slope of the band of a line and how far the line reaches above and
// below the straight line with that slope.
static void SetBandSlope(const NeuralLine &line, float slope, LineBand *band) {
  band->slope = slope;
  if (line.x.empty()) {
    band->above = line.top - band->y;
    band->below = line.bottom - band->y;
    return;
  }
  band->above = std::numeric_limits<float>::max();
  band->below = std::numeric_limits<float>::lowest();
  for (size_t i = 0; i < line.x.size(); ++i) {
    const float y = band->y + slope * (line.x[i] - band->x);
    band->above = std::min(band->above, line.upper[i] - y);
    band->below = std::max(band->below, line.lower[i] - y);
  }
}

// Returns the band of a line with the slope of the straight line which fits
// the middle of the line best.
static LineBand FitBand(const NeuralLine &line) {
  LineBand band;
  band.x = (line.left + line.right) / 2;
  band.y = (line.top + line.bottom) / 2;
  const size_t n = line.x.size();
  double slope = 0.0;
  if (n > 0) {
    double mean_x = 0.0;
    double mean_y = 0.0;
    for (size_t i = 0; i < n; ++i) {
      mean_x += line.x[i];
      mean_y += (line.upper[i] + line.lower[i]) / 2;
    }
    mean_x /= n;
    mean_y /= n;
    double sum_xx = 0.0;
    double sum_xy = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double dx = line.x[i] - mean_x;
      sum_xx += dx * dx;
      sum_xy += dx * ((line.upper[i] + line.lower[i]) / 2 - mean_y);
    }
    band.x = mean_x;
    band.y = mean_y;
    if (sum_xx > 0.0) {
      slope = sum_xy / sum_xx;
    }
  }
  SetBandSlope(line, slope, &band);
  return band;
}

// Returns true if a horizontal rule lies between the line a and the line b
// below it: a row of pixels between the middle of a and the upper quarter of
// b which is dark over the width which the two lines share. Pixels up to the
// grey level dark are dark.
static bool RuleBetween(Pix *grey, int dark, const NeuralLine &a,
                        const NeuralLine &b, float line_height) {
  const int x0 = std::max(0, static_cast<int>(std::max(a.left, b.left)));
  const int x1 =
      std::min(pixGetWidth(grey), static_cast<int>(std::min(a.right, b.right)));
  if (x1 - x0 < 2 * line_height) {
    return false;
  }
  const int y0 = std::max(0, static_cast<int>((a.top + a.bottom) / 2) + 1);
  const int y1 = std::min(pixGetHeight(grey),
                          static_cast<int>(b.top + 0.25f * (b.bottom - b.top)));
  if (y1 - y0 < 2) {
    return false;
  }
  const int pieces = std::max(
      1, static_cast<int>(std::lround((x1 - x0) / (kRulePiece * line_height))));
  const float max_shift = std::max(kRuleShiftPixels, kRuleShift * line_height);
  const int wpl = pixGetWpl(grey);
  const l_uint32 *data = pixGetData(grey);
  int last_row = 0;
  for (int k = 0; k < pieces; ++k) {
    const int left = x0 + static_cast<int64_t>(x1 - x0) * k / pieces;
    const int right = x0 + static_cast<int64_t>(x1 - x0) * (k + 1) / pieces;
    int best = -1;
    int best_row = y0;
    for (int y = y0; y < y1; ++y) {
      const l_uint32 *row = data + static_cast<size_t>(y) * wpl;
      int count = 0;
      for (int x = left; x < right; ++x) {
        count += static_cast<int>(GET_DATA_BYTE(row, x)) <= dark;
      }
      if (count > best) {
        best = count;
        best_row = y;
      }
    }
    if (best < kRuleFill * (right - left) ||
        (k > 0 && std::abs(best_row - last_row) > max_shift)) {
      return false;
    }
    last_row = best_row;
  }
  return true;
}

std::vector<int> NeuralOrderLines(std::vector<NeuralLine> *lines_ptr,
                                  Pix *grey) {
  std::vector<NeuralLine> &lines = *lines_ptr;
  const size_t n = lines.size();
  std::vector<int> by_y(n);
  std::iota(by_y.begin(), by_y.end(), 0);
  std::vector<float> cy(n), heights(n);
  for (size_t i = 0; i < n; ++i) {
    cy[i] = (lines[i].top + lines[i].bottom) / 2;
    heights[i] = lines[i].bottom - lines[i].top;
  }
  std::stable_sort(by_y.begin(), by_y.end(),
                   [&](int a, int b) { return cy[a] < cy[b]; });
  if (n == 0) {
    return by_y;
  }
  if (n > kMaxOrderedLines) {
    for (size_t i = 0; i < n; ++i) {
      lines[by_y[i]].block = i;
    }
    return by_y;
  }
  // On a slanted page the boxes of lines which follow each other overlap, as
  // the boxes of the pieces of a row do on a level page, and the pieces of a
  // row lie on different levels. So the lines are compared as straight bands
  // with the slope of the text: a long line has its own slope, a short one
  // the slope of the long lines of the page.
  std::vector<LineBand> bands(n);
  std::vector<uint8_t> is_long(n, 0);
  std::vector<float> slopes;
  for (size_t i = 0; i < n; ++i) {
    bands[i] = FitBand(lines[i]);
    is_long[i] = lines[i].right - lines[i].left >=
                 kSlopeWidth * (bands[i].below - bands[i].above);
    if (is_long[i]) {
      slopes.push_back(bands[i].slope);
    }
  }
  const float page_slope = Median(slopes);
  for (size_t i = 0; i < n; ++i) {
    if (!is_long[i]) {
      SetBandSlope(lines[i], page_slope, &bands[i]);
    }
    heights[i] = bands[i].below - bands[i].above;
  }
  const float line_height = Median(heights);
  // How far the band of b lies below the band of a: from the lower edge of a
  // to the upper edge of b (gap) and from middle to middle (down). Both bands
  // get the slope of the wider line for that.
  auto offset = [&](int a, int b) {
    const float width_a = lines[a].right - lines[a].left;
    const float width_b = lines[b].right - lines[b].left;
    const int wider =
        width_a > width_b || (width_a == width_b && a < b) ? a : b;
    return bands[b].y - bands[a].y -
           bands[wider].slope * (bands[b].x - bands[a].x);
  };
  auto gap = [&](int a, int b) {
    return offset(a, b) + bands[b].above - bands[a].below;
  };
  auto down = [&](int a, int b) {
    return offset(a, b) + (bands[b].above + bands[b].below) / 2 -
           (bands[a].above + bands[a].below) / 2;
  };
  // a and b share a column / a row: they overlap by more than half of the
  // narrower / lower one.
  Flags same_column(n), same_row(n);
  std::vector<std::vector<int>> row_mates(n);
  for (size_t a = 0; a < n; ++a) {
    for (size_t b = 0; b < n; ++b) {
      const NeuralLine &la = lines[a];
      const NeuralLine &lb = lines[b];
      const float ox =
          std::min(la.right, lb.right) - std::max(la.left, lb.left);
      const float oy =
          std::min({-gap(a, b), -gap(b, a), heights[a], heights[b]});
      same_column(a, b) =
          ox > 0.5f * std::min(la.right - la.left, lb.right - lb.left);
      same_row(a, b) = a != b && oy > 0.5f * std::min(heights[a], heights[b]);
      if (same_row(a, b)) {
        row_mates[a].push_back(b);
      }
    }
  }
  // a spans the row of b: a overlaps b and another line of the row of b. Such
  // a line, a heading over two columns for example, ends the blocks above it.
  // Lines which are much narrower than a do not count: a number at the end of
  // a line or a speck beside it is no column.
  auto is_column = [&lines](int a, int b) {
    return lines[b].right - lines[b].left >=
           kColumnPart * (lines[a].right - lines[a].left);
  };
  Flags spans(n);
  for (size_t a = 0; a < n; ++a) {
    for (size_t k = 0; k < n; ++k) {
      if (same_column(a, k) && is_column(a, k)) {
        for (int b : row_mates[k]) {
          if (same_column(a, b) && is_column(a, b)) {
            spans(a, b) = true;
          }
        }
      }
    }
  }
  // b follows a: it lies closely below a in the same column.
  auto follows = [&](int a, int b) {
    return same_column(a, b) && down(a, b) > 0 &&
           gap(a, b) < 0.8f * line_height && !same_row(a, b);
  };
  // A row which a line spans is the start or the end of columns only if one
  // of its lines goes on in its column on the other side, with a line which
  // does not span the row itself. Otherwise it is a single row between wide
  // lines, a label and its number in a table for example, and no block ends
  // there. The lines of such a row lie side by side: lines which follow each
  // other share a row as well if they overlap by more than half, on a warped
  // page for example, and these stay as they are. The first line of the row
  // goes on with the block, the others are its pieces.
  std::vector<uint8_t> goes_up(n, 0), goes_down(n, 0);
  for (size_t a = 0; a < n; ++a) {
    for (size_t b = 0; b < n; ++b) {
      if (follows(a, b)) {
        goes_down[a] |= !spans(b, a);
        goes_up[b] |= !spans(a, b);
      }
    }
  }
  std::vector<std::pair<int, int>> single_rows;
  for (size_t a = 0; a < n; ++a) {
    for (size_t b = 0; b < n; ++b) {
      if (!spans(a, b) || same_row(a, b)) {
        continue;
      }
      const std::vector<uint8_t> &goes_on =
          down(a, b) > 0 ? goes_down : goes_up;
      bool columns = goes_on[b];
      bool first = true;
      for (int mate : row_mates[b]) {
        if (spans(a, mate)) {
          columns = columns || goes_on[mate] || same_column(b, mate) ||
                    same_row(a, mate);
          first = first && lines[b].left <= lines[mate].left;
        }
      }
      if (!columns && first) {
        single_rows.emplace_back(a, b);
      }
    }
  }
  for (const auto &row : single_rows) {
    spans(row.first, row.second) = false;
  }
  // The cost of b as the line after a, if it can be: b is the next line below
  // a in the same column.
  const float kInf = std::numeric_limits<float>::infinity();
  auto cost = [&](int a, int b) {
    if (!follows(a, b) || spans(a, b) || spans(b, a)) {
      return kInf;
    }
    return std::max(gap(a, b), -line_height) * 4 +
           std::fabs(lines[a].left - lines[b].left) * 0.01f + down(a, b);
  };
  // Each line gets the nearest line below, and each line keeps the nearest
  // line above.
  std::vector<int> next(n, -1), prev(n, -1);
  for (int a : by_y) {
    int best = -1;
    float best_cost = kInf;
    for (size_t b = 0; b < n; ++b) {
      const float c = cost(a, b);
      if (c < best_cost) {
        best_cost = c;
        best = b;
      }
    }
    if (best < 0 || (prev[best] >= 0 && cost(prev[best], best) <= best_cost)) {
      continue;
    }
    if (prev[best] >= 0) {
      next[prev[best]] = -1;
    }
    prev[best] = a;
    next[a] = best;
  }
  // A horizontal rule between two lines ends the block.
  if (grey != nullptr && pixGetDepth(grey) == 8) {
    const int dark = DarkLevel(grey);
    for (size_t a = 0; a < n; ++a) {
      const int b = next[a];
      if (b >= 0 && RuleBetween(grey, dark, lines[a], lines[b], line_height)) {
        next[a] = -1;
        prev[b] = -1;
      }
    }
  }
  // The chains are the blocks.
  for (auto &line : lines) {
    line.block = -1;
  }
  std::vector<std::vector<int>> blocks;
  for (int a : by_y) {
    if (prev[a] >= 0 || lines[a].block >= 0) {
      continue;
    }
    blocks.emplace_back();
    for (int k = a; k >= 0 && lines[k].block < 0; k = next[k]) {
      lines[k].block = blocks.size() - 1;
      blocks.back().push_back(k);
    }
  }
  for (size_t a = 0; a < n; ++a) {
    if (lines[a].block < 0) {
      lines[a].block = blocks.size();
      blocks.push_back({static_cast<int>(a)});
    }
  }
  // A line which is a block of its own and lies in the row of a line of a
  // larger block, within the width of that block, is a piece of that row. It
  // joins the block of the nearest such line.
  const size_t num_chains = blocks.size();
  std::vector<float> block_left(num_chains), block_right(num_chains);
  for (size_t i = 0; i < num_chains; ++i) {
    block_left[i] = std::numeric_limits<float>::max();
    block_right[i] = std::numeric_limits<float>::lowest();
    for (int k : blocks[i]) {
      block_left[i] = std::min(block_left[i], lines[k].left);
      block_right[i] = std::max(block_right[i], lines[k].right);
    }
  }
  // The line of a chain in whose row a piece lies, and the pieces of a line.
  std::vector<int> anchor(n, -1);
  std::vector<std::vector<int>> pieces(n);
  for (size_t p = 0; p < n; ++p) {
    if (blocks[lines[p].block].size() != 1) {
      continue;
    }
    int best = -1;
    float best_distance = std::numeric_limits<float>::max();
    for (int j : row_mates[p]) {
      const int block = lines[j].block;
      if (blocks[block].size() < 2 ||
          lines[p].left < block_left[block] - line_height ||
          lines[p].right > block_right[block] + line_height) {
        continue;
      }
      const float distance = std::max({lines[p].left - lines[j].right,
                                       lines[j].left - lines[p].right, 0.0f});
      if (distance < best_distance) {
        best_distance = distance;
        best = j;
      }
    }
    if (best >= 0) {
      anchor[p] = anchor[best] >= 0 ? anchor[best] : best;
      pieces[anchor[p]].push_back(p);
      lines[p].block = lines[best].block;
    }
  }
  std::vector<std::vector<int>> merged;
  for (const auto &chain : blocks) {
    if (anchor[chain[0]] >= 0) {
      continue;
    }
    std::vector<int> block;
    for (int k : chain) {
      std::vector<int> row = pieces[k];
      row.push_back(k);
      std::stable_sort(row.begin(), row.end(), [&lines](int a, int b) {
        return lines[a].left < lines[b].left;
      });
      block.insert(block.end(), row.begin(), row.end());
    }
    for (int k : block) {
      lines[k].block = merged.size();
    }
    merged.push_back(std::move(block));
  }
  blocks.swap(merged);
  std::vector<int> result;
  result.reserve(n);
  for (int block : OrderBlocks(blocks, lines, line_height)) {
    result.insert(result.end(), blocks[block].begin(), blocks[block].end());
  }
  return result;
}

float NeuralSecondScale(const std::vector<NeuralComponent> &components,
                        int width, float first_scale, float core) {
  float scale = first_scale;
  if (!components.empty()) {
    // Thickness and length of each component.
    std::vector<std::pair<float, int>> cores;
    std::vector<float> thickness;
    cores.reserve(components.size());
    thickness.reserve(components.size());
    double length = 0.0;
    for (const NeuralComponent &comp : components) {
      const int comp_length = std::max(comp.right - comp.left, 1);
      cores.emplace_back(static_cast<float>(comp.area) / comp_length,
                         comp_length);
      thickness.push_back(cores.back().first);
      length += comp_length;
    }
    // The thickness which half of the length of all components stays below.
    std::sort(cores.begin(), cores.end());
    float long_thickness = cores.back().first;
    double sum = 0.0;
    for (const auto &entry : cores) {
      sum += entry.second;
      if (2 * sum >= length) {
        long_thickness = entry.first;
        break;
      }
    }
    float found = Median(thickness);
    if (long_thickness > kScrapThickness * found) {
      found = long_thickness;
    }
    scale = first_scale * core / std::max(found, 1.0f);
    if (length < kMinFirstPassLength * first_scale * width) {
      scale = std::min(scale, first_scale);
    }
  }
  return std::min(std::max(scale, kMinScale), kMaxScale);
}

bool NeuralLineFinder::Components(
    Pix *grey, float scale, std::vector<NeuralComponent> *components,
    std::vector<NeuralComponent> *image_components) const {
  components->clear();
  if (image_components != nullptr) {
    image_components->clear();
  }
  Pix *scaled = scale == 1.0f ? pixClone(grey)
                              : pixScaleGeneral(grey, scale, scale, 0.0f, 0);
  if (scaled == nullptr) {
    return false;
  }
  const int width = pixGetWidth(scaled);
  const int height = pixGetHeight(scaled);
  if (width < 2 * kSizeUnit || height < 2 * kSizeUnit) {
    pixDestroy(&scaled);
    return true; // Too small for text lines.
  }
  std::vector<float> image(static_cast<size_t>(width) * height);
  const int wpl = pixGetWpl(scaled);
  const l_uint32 *data = pixGetData(scaled);
  for (int y = 0; y < height; ++y) {
    const l_uint32 *line = data + static_cast<size_t>(y) * wpl;
    float *dest = &image[static_cast<size_t>(y) * width];
    for (int x = 0; x < width; ++x) {
      dest[x] = GET_DATA_BYTE(line, x) * (1.0f / 255);
    }
  }
  pixDestroy(&scaled);
  std::vector<uint8_t> mask, image_mask;
  net_.Forward(image.data(), height, width, 0.5f, &mask,
               image_components != nullptr ? &image_mask : nullptr);
  if (!image_mask.empty()) {
    NeuralFindComponents(image_mask, ImageCells(height), ImageCells(width),
                         image_components);
  }
  std::vector<NeuralComponent> all;
  NeuralFindComponents(mask, height, width, &all);
  for (NeuralComponent &comp : all) {
    if (comp.area >= kMinArea && comp.right - comp.left >= kMinWidth) {
      components->push_back(std::move(comp));
    }
  }
  return true;
}

// Returns the grey level up to which a pixel of grey is dark: the level which
// separates the dark pixels from the light ones best (Otsu).
static int DarkLevel(Pix *grey) {
  const int width = pixGetWidth(grey);
  const int height = pixGetHeight(grey);
  const int wpl = pixGetWpl(grey);
  const l_uint32 *data = pixGetData(grey);
  // Every fourth pixel of every fourth row is enough.
  double histogram[256] = {};
  for (int y = 0; y < height; y += 4) {
    const l_uint32 *row = data + static_cast<size_t>(y) * wpl;
    for (int x = 0; x < width; x += 4) {
      ++histogram[GET_DATA_BYTE(row, x)];
    }
  }
  double total = 0.0;
  double sum = 0.0;
  for (int i = 0; i < 256; ++i) {
    total += histogram[i];
    sum += i * histogram[i];
  }
  // If several levels are equally good, the middle one is taken, so that an
  // image with one grey level only is light if it is white.
  double best = -1.0;
  int first = 127;
  int last = 127;
  double count = 0.0;
  double dark_sum = 0.0;
  for (int level = 0; level < 255; ++level) {
    count += histogram[level];
    dark_sum += level * histogram[level];
    const double light = total - count;
    double between = 0.0;
    if (count > 0.0 && light > 0.0) {
      const double diff = dark_sum / count - (sum - dark_sum) / light;
      between = count * light * diff * diff;
    }
    if (between > best) {
      best = between;
      first = last = level;
    } else if (between == best) {
      last = level;
    }
  }
  return (first + last) / 2;
}

void NeuralFitImages(Pix *grey, int max_growth,
                     std::vector<NeuralImage> *images) {
  if (grey == nullptr || pixGetDepth(grey) != 8 || images->empty()) {
    return;
  }
  const int width = pixGetWidth(grey);
  const int height = pixGetHeight(grey);
  const int wpl = pixGetWpl(grey);
  const l_uint32 *data = pixGetData(grey);
  const int dark_level = DarkLevel(grey);
  max_growth = std::max(0, max_growth);
  std::vector<NeuralImage> fitted;
  std::vector<uint8_t> mask;
  std::vector<NeuralComponent> components;
  for (const NeuralImage &image : *images) {
    const int left = std::max(0, static_cast<int>(std::floor(image.left)));
    const int top = std::max(0, static_cast<int>(std::floor(image.top)));
    const int right = std::min(width, static_cast<int>(std::ceil(image.right)));
    const int bottom =
        std::min(height, static_cast<int>(std::ceil(image.bottom)));
    if (right <= left || bottom <= top) {
      continue;
    }
    // The dark pixels of the box and of what is around it.
    const int win_left = std::max(0, left - max_growth);
    const int win_top = std::max(0, top - max_growth);
    const int win_right = std::min(width, right + max_growth);
    const int win_bottom = std::min(height, bottom + max_growth);
    const int win_width = win_right - win_left;
    const int win_height = win_bottom - win_top;
    mask.assign(static_cast<size_t>(win_width) * win_height, 0);
    int64_t dark = 0;
    for (int y = win_top; y < win_bottom; ++y) {
      const l_uint32 *row = data + static_cast<size_t>(y) * wpl;
      uint8_t *m = mask.data() + static_cast<size_t>(y - win_top) * win_width;
      const bool inside = y >= top && y < bottom;
      for (int x = win_left; x < win_right; ++x) {
        if (static_cast<int>(GET_DATA_BYTE(row, x)) <= dark_level) {
          m[x - win_left] = 1;
          dark += inside && x >= left && x < right;
        }
      }
    }
    const int64_t area = static_cast<int64_t>(right - left) * (bottom - top);
    const bool at_edge =
        left == 0 || top == 0 || right == width || bottom == height;
    if (at_edge && dark > kMaxEdgeImageDark * area) {
      continue;
    }
    // A shape which reaches the border of the window is larger than an image
    // may grow, for example the frame of an advertisement.
    components.clear();
    NeuralFindComponents(mask, win_height, win_width, &components);
    int new_left = left;
    int new_top = top;
    int new_right = right;
    int new_bottom = bottom;
    for (const NeuralComponent &comp : components) {
      if ((comp.left == 0 && win_left > 0) || (comp.top == 0 && win_top > 0) ||
          (comp.right == win_width && win_right < width) ||
          (comp.bottom == win_height && win_bottom < height)) {
        continue;
      }
      const int comp_left = comp.left + win_left;
      const int comp_top = comp.top + win_top;
      const int comp_right = comp.right + win_left;
      const int comp_bottom = comp.bottom + win_top;
      const int64_t overlap =
          static_cast<int64_t>(std::max(
              0, std::min(comp_right, right) - std::max(comp_left, left))) *
          std::max(0, std::min(comp_bottom, bottom) - std::max(comp_top, top));
      const int64_t comp_area = static_cast<int64_t>(comp_right - comp_left) *
                                (comp_bottom - comp_top);
      if (2 * overlap > comp_area) {
        new_left = std::min(new_left, comp_left);
        new_top = std::min(new_top, comp_top);
        new_right = std::max(new_right, comp_right);
        new_bottom = std::max(new_bottom, comp_bottom);
      }
    }
    NeuralImage result = image;
    result.left = std::min<float>(image.left, new_left);
    result.top = std::min<float>(image.top, new_top);
    result.right = std::max<float>(image.right, new_right);
    result.bottom = std::max<float>(image.bottom, new_bottom);
    fitted.push_back(result);
  }
  images->swap(fitted);
}

namespace {

// An 8 bit grey image.
struct GreyImage {
  const l_uint32 *data;
  int wpl;
  int width;
  int height;
  int At(int x, int y) const {
    return GET_DATA_BYTE(data + static_cast<size_t>(y) * wpl, x);
  }
};

// Returns the mean height of a line.
float LineHeight(const NeuralLine &line) {
  double sum = 0.0;
  for (size_t i = 0; i < line.x.size(); ++i) {
    sum += line.lower[i] - line.upper[i];
  }
  return std::max(1.0f, static_cast<float>(sum / line.x.size()));
}

// Gets the upper and the lower edge of a line at x.
void EdgesAt(const NeuralLine &line, float x, float *upper, float *lower) {
  size_t i = 1;
  while (i + 1 < line.x.size() && line.x[i] < x) {
    ++i;
  }
  const float x0 = line.x[i - 1];
  const float x1 = line.x[i];
  const float t =
      x1 > x0 ? std::min(1.0f, std::max(0.0f, (x - x0) / (x1 - x0))) : 0.0f;
  *upper = line.upper[i - 1] + t * (line.upper[i] - line.upper[i - 1]);
  *lower = line.lower[i - 1] + t * (line.lower[i] - line.lower[i - 1]);
}

// Gets the grey level of the darkest fiftieth and the median of a histogram.
// Returns false if there is too little contrast for text.
bool TextLevels(const int *histogram, int *dark, int *median) {
  int64_t total = 0;
  for (int i = 0; i < 256; ++i) {
    total += histogram[i];
  }
  if (total == 0) {
    return false;
  }
  *dark = -1;
  *median = 255;
  int64_t count = 0;
  for (int i = 0; i < 256; ++i) {
    count += histogram[i];
    if (*dark < 0 && count * 50 >= total) {
      *dark = i;
    }
    if (count * 2 >= total) {
      *median = i;
      break;
    }
  }
  return *median - *dark >= kMinContrast;
}

// Returns the contrast of a line: the difference between the grey level of
// its paper, which a tenth of its pixels exceed, and the grey level of its
// darkest hundredth. Returns -1 for a line outside the image.
int LineContrast(const GreyImage &grey, const NeuralLine &line) {
  int histogram[256] = {};
  int64_t total = 0;
  const int x0 = std::max(0, static_cast<int>(line.left));
  const int x1 = std::min(grey.width, static_cast<int>(line.right) + 1);
  for (int x = x0; x < x1; ++x) {
    float upper;
    float lower;
    EdgesAt(line, x, &upper, &lower);
    const int y0 = std::max(0, static_cast<int>(upper));
    const int y1 = std::min(grey.height, static_cast<int>(lower) + 1);
    for (int y = y0; y < y1; ++y) {
      ++histogram[grey.At(x, y)];
      ++total;
    }
  }
  if (total == 0) {
    return -1;
  }
  int dark = -1;
  int64_t count = 0;
  for (int i = 0; i < 256; ++i) {
    count += histogram[i];
    if (dark < 0 && count * 100 >= total) {
      dark = i;
    }
    if (count * 10 >= total * 9) {
      return i - dark;
    }
  }
  return 255 - dark;
}

// Returns true if a vertical rule runs through the columns [x0, x1) from
// top to bottom.
bool HasRule(const GreyImage &grey, int x0, int x1, int top, int bottom,
             int margin) {
  x0 = std::max(0, x0 - 2);
  x1 = std::min(grey.width, x1 + 2);
  top = std::max(0, top);
  bottom = std::min(grey.height, bottom);
  if (x1 <= x0 || bottom <= top) {
    return false;
  }
  int histogram[256] = {};
  const int left = std::max(0, x0 - margin);
  const int right = std::min(grey.width, x1 + margin);
  for (int y = top; y < bottom; y += 2) {
    for (int x = left; x < right; x += 2) {
      ++histogram[grey.At(x, y)];
    }
  }
  int dark;
  int median;
  if (!TextLevels(histogram, &dark, &median)) {
    return false;
  }
  // A thin rule is grey, not black, and it may lean by a pixel or two.
  const float level = median - kRuleContrast * (median - dark);
  const int width = x1 - x0;
  std::vector<int> filled(width, 0);
  std::vector<uint8_t> is_dark(width);
  for (int y = top; y < bottom; ++y) {
    for (int x = x0; x < x1; ++x) {
      is_dark[x - x0] = grey.At(x, y) < level;
    }
    for (int i = 0; i < width; ++i) {
      bool any = false;
      for (int k = std::max(0, i - 2); k <= std::min(width - 1, i + 2); ++k) {
        any = any || is_dark[k];
      }
      filled[i] += any;
    }
  }
  const float needed = kRuleFill * (bottom - top);
  return std::any_of(filled.begin(), filled.end(),
                     [needed](int count) { return count > needed; });
}

// Returns true if b lies to the right of a in the same row, at most
// max_distance line heights away. a starts left of b.
bool SideBySide(const NeuralLine &a, float a_height, const NeuralLine &b,
                float b_height, float max_distance) {
  if (b.left - a.right > max_distance * a_height || b.right <= a.right) {
    return false;
  }
  const float ratio = a_height / b_height;
  if (!(ratio > 0.7f && ratio < 1.43f)) {
    return false;
  }
  const float overlap = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
  if (overlap < 0.6f * std::min(a.bottom - a.top, b.bottom - b.top)) {
    return false;
  }
  // Not two lines of which one lies over half of the other.
  return std::min(a.right, b.right) - b.left <=
         0.5f * std::min(a.right - a.left, b.right - b.left);
}

// Returns the width of the widest white gap between the text of a and of b
// where the two lines meet. b lies to the right of a. The gap is endless if
// a vertical rule runs between the lines or if no text is found there.
float GapBetween(const GreyImage &grey, const NeuralLine &a, float a_height,
                 const NeuralLine &b, float b_height) {
  const float endless = std::numeric_limits<float>::max();
  const float height = std::min(a_height, b_height);
  const float zone0 = std::min(a.right, b.left) - 0.3f * height;
  const float zone1 = std::max(a.right, b.left) + 0.3f * height;
  if (HasRule(grey, static_cast<int>(zone0), static_cast<int>(zone1) + 1,
              static_cast<int>(std::min(a.top, b.top) - 0.6f * height),
              static_cast<int>(std::max(a.bottom, b.bottom) + 0.6f * height),
              static_cast<int>(3 * height))) {
    return endless;
  }
  const int x0 = std::max(
      0, static_cast<int>(std::max(std::min(a.left, b.left), zone0 - height)));
  const int x1 = std::min(
      grey.width,
      static_cast<int>(std::min(std::max(a.right, b.right), zone1 + height)) +
          1);
  if (x1 <= x0) {
    return endless;
  }
  // The rows of each column in which the small letters of the lines stand.
  const int width = x1 - x0;
  const NeuralLine *both[2] = {&a, &b};
  std::vector<int> band_top[2];
  std::vector<int> band_bottom[2];
  int histogram[256] = {};
  for (int n = 0; n < 2; ++n) {
    const NeuralLine &line = *both[n];
    band_top[n].assign(width, 0);
    band_bottom[n].assign(width, 0);
    for (int x = x0; x < x1; ++x) {
      if (x < line.left || x >= line.right) {
        continue;
      }
      float upper;
      float lower;
      EdgesAt(line, x + 0.5f, &upper, &lower);
      const float thick = lower - upper;
      const int top = std::max(0, static_cast<int>(upper + 0.15f * thick));
      const int bottom =
          std::min(grey.height, static_cast<int>(lower - 0.25f * thick) + 1);
      band_top[n][x - x0] = top;
      band_bottom[n][x - x0] = bottom;
      for (int y = top; y < bottom; ++y) {
        ++histogram[grey.At(x, y)];
      }
    }
  }
  int dark;
  int median;
  if (!TextLevels(histogram, &dark, &median)) {
    return endless;
  }
  const int level = (dark + median) / 2;
  float best = 0.0f;
  int run_start = -1;
  for (int i = 0; i <= width; ++i) {
    bool ink = i == width;
    for (int n = 0; n < 2 && !ink; ++n) {
      int count = 0;
      for (int y = band_top[n][i]; y < band_bottom[n][i]; ++y) {
        count += grey.At(x0 + i, y) < level;
      }
      ink = count >= 2;
    }
    if (!ink && run_start < 0) {
      run_start = i;
    } else if (ink && run_start >= 0) {
      if (x0 + i > zone0 && x0 + run_start < zone1) {
        best = std::max(best, static_cast<float>(i - run_start));
      }
      run_start = -1;
    }
  }
  return best;
}

// Puts b at the end of a. Returns false if that gives no line.
bool AppendLine(const NeuralLine &b, NeuralLine *a) {
  const float split = b.left < a->right ? (a->right + b.left) / 2 : a->right;
  NeuralLine joined;
  for (size_t i = 0; i < a->x.size(); ++i) {
    if (i == 0 || a->x[i] <= split) {
      joined.x.push_back(a->x[i]);
      joined.upper.push_back(a->upper[i]);
      joined.lower.push_back(a->lower[i]);
    }
  }
  for (size_t i = 0; i < b.x.size(); ++i) {
    if (b.x[i] > joined.x.back() && (b.x[i] > split || i + 1 == b.x.size())) {
      joined.x.push_back(b.x[i]);
      joined.upper.push_back(b.upper[i]);
      joined.lower.push_back(b.lower[i]);
    }
  }
  if (joined.x.size() < 2) {
    return false;
  }
  joined.left = joined.x.front();
  joined.right = joined.x.back();
  joined.top = *std::min_element(joined.upper.begin(), joined.upper.end());
  joined.bottom = *std::max_element(joined.lower.begin(), joined.lower.end());
  *a = std::move(joined);
  return true;
}

} // namespace

int NeuralJoinLines(Pix *grey_pix, std::vector<NeuralLine> *lines) {
  if (grey_pix == nullptr || pixGetDepth(grey_pix) != 8 || lines->size() < 2) {
    return 0;
  }
  const GreyImage grey = {pixGetData(grey_pix), pixGetWpl(grey_pix),
                          pixGetWidth(grey_pix), pixGetHeight(grey_pix)};
  // The places where two lines of a row are apart for good.
  struct Border {
    float y;
    float left_end;
    float right_start;
  };
  std::vector<Border> borders;
  int joined = 0;
  for (bool first = true;; first = false) {
    const size_t num_lines = lines->size();
    std::vector<float> heights(num_lines);
    std::vector<size_t> order(num_lines);
    for (size_t i = 0; i < num_lines; ++i) {
      heights[i] = LineHeight((*lines)[i]);
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [lines](size_t i, size_t j) {
      return (*lines)[i].left < (*lines)[j].left;
    });
    const float max_distance = first ? kColumnDistance : kJoinDistance;
    std::vector<std::pair<size_t, size_t>> pairs;
    for (size_t m = 0; m < num_lines; ++m) {
      const size_t i = order[m];
      const NeuralLine &a = (*lines)[i];
      for (size_t n = m + 1; n < num_lines; ++n) {
        const size_t j = order[n];
        const NeuralLine &b = (*lines)[j];
        if (b.left - a.right > max_distance * heights[i]) {
          break;
        }
        if (!SideBySide(a, heights[i], b, heights[j], max_distance)) {
          continue;
        }
        const float gap = GapBetween(grey, a, heights[i], b, heights[j]);
        if (gap >= kJoinGap * std::min(heights[i], heights[j])) {
          if (first) {
            borders.push_back({(a.top + a.bottom) / 2, a.right, b.left});
          }
        } else if (b.left - a.right <= kJoinDistance * heights[i]) {
          pairs.emplace_back(i, j);
        }
      }
    }
    std::vector<bool> gone(num_lines, false);
    std::vector<bool> changed(num_lines, false);
    bool any = false;
    for (const auto &pair : pairs) {
      NeuralLine &a = (*lines)[pair.first];
      const NeuralLine &b = (*lines)[pair.second];
      if (gone[pair.first] || gone[pair.second] || changed[pair.first] ||
          changed[pair.second]) {
        continue;
      }
      const float height = std::min(heights[pair.first], heights[pair.second]);
      const float y = (a.top + a.bottom) / 2;
      // A column of a table: a row near this one is apart at the same place.
      const bool column = std::any_of(
          borders.begin(), borders.end(), [&a, &b, height, y](const Border &c) {
            const float dy = std::fabs(c.y - y);
            return dy > 0.5f * height && dy <= kColumnRows * height &&
                   (std::fabs(c.left_end - a.right) <= kColumnShift * height ||
                    std::fabs(c.right_start - b.left) <= kColumnShift * height);
          });
      if (!column && AppendLine(b, &a)) {
        gone[pair.second] = true;
        changed[pair.first] = true;
        any = true;
        ++joined;
      }
    }
    if (!any) {
      break;
    }
    std::vector<NeuralLine> kept;
    kept.reserve(num_lines);
    for (size_t i = 0; i < num_lines; ++i) {
      if (!gone[i]) {
        kept.push_back(std::move((*lines)[i]));
      }
    }
    lines->swap(kept);
  }
  return joined;
}

int NeuralDropFaintLines(Pix *grey_pix, std::vector<NeuralLine> *lines) {
  const size_t num_lines = lines->size();
  if (grey_pix == nullptr || pixGetDepth(grey_pix) != 8 || num_lines < 2) {
    return 0;
  }
  const GreyImage grey = {pixGetData(grey_pix), pixGetWpl(grey_pix),
                          pixGetWidth(grey_pix), pixGetHeight(grey_pix)};
  std::vector<int> contrast(num_lines);
  std::vector<std::pair<int, float>> lengths;
  lengths.reserve(num_lines);
  double length = 0.0;
  for (size_t i = 0; i < num_lines; ++i) {
    const NeuralLine &line = (*lines)[i];
    contrast[i] = LineContrast(grey, line);
    if (contrast[i] >= 0) {
      lengths.emplace_back(contrast[i], line.right - line.left);
      length += line.right - line.left;
    }
  }
  if (lengths.empty()) {
    return 0;
  }
  // The contrast of the text of the page: half of the length of its lines
  // has less. So it is the contrast of the faint lines on a page where most
  // of the text is faint, and nothing is removed from such a page.
  std::sort(lengths.begin(), lengths.end());
  int text_contrast = lengths.back().first;
  double sum = 0.0;
  for (const auto &entry : lengths) {
    sum += entry.second;
    if (2 * sum >= length) {
      text_contrast = entry.first;
      break;
    }
  }
  const float min_contrast = kFaintLine * text_contrast;
  std::vector<NeuralLine> kept;
  kept.reserve(num_lines);
  for (size_t i = 0; i < num_lines; ++i) {
    if (contrast[i] < 0 || contrast[i] >= min_contrast) {
      kept.push_back(std::move((*lines)[i]));
    }
  }
  lines->swap(kept);
  return static_cast<int>(num_lines - lines->size());
}

int NeuralDropPictureLines(const std::vector<NeuralImage> &images,
                           float line_height, std::vector<NeuralLine> *lines) {
  const size_t num_lines = lines->size();
  // The short lines inside an image.
  std::vector<bool> scrap(num_lines, false);
  for (size_t i = 0; i < num_lines; ++i) {
    const NeuralLine &line = (*lines)[i];
    const float line_width = line.right - line.left;
    if (line_width >= kMinPictureLine * line_height) {
      continue;
    }
    const float half_area = 0.5f * line_width * (line.bottom - line.top);
    for (const NeuralImage &image : images) {
      const float common_width =
          std::min(line.right, image.right) - std::max(line.left, image.left);
      const float common_height =
          std::min(line.bottom, image.bottom) - std::max(line.top, image.top);
      if (common_width > 0.0f && common_height > 0.0f &&
          common_width * common_height > half_area &&
          line_width < kMinPictureLinePart * (image.right - image.left)) {
        scrap[i] = true;
        break;
      }
    }
  }
  // Those which end a text stay.
  std::vector<NeuralLine> kept;
  kept.reserve(num_lines);
  for (size_t i = 0; i < num_lines; ++i) {
    NeuralLine &line = (*lines)[i];
    bool drop = scrap[i];
    if (drop) {
      const float line_width = line.right - line.left;
      const float height = line.bottom - line.top;
      for (size_t j = 0; j < num_lines; ++j) {
        const NeuralLine &other = (*lines)[j];
        if (scrap[j] || other.right - other.left <= line_width) {
          continue;
        }
        const float other_height = other.bottom - other.top;
        const float common_width =
            std::min(line.right, other.right) - std::max(line.left, other.left);
        const float gap =
            std::max(other.top - line.bottom, line.top - other.bottom);
        if (common_width >= 0.5f * line_width &&
            gap < kPictureTextGap * other_height &&
            gap > -kPictureTextOverlap * other_height &&
            std::min(height, other_height) >=
                kPictureTextHeight * std::max(height, other_height)) {
          drop = false;
          break;
        }
      }
    }
    if (!drop) {
      // The move leaves the box of the line, which is still read, as it is.
      kept.push_back(std::move(line));
    }
  }
  lines->swap(kept);
  return static_cast<int>(num_lines - lines->size());
}

int NeuralDropEdgeLines(int width, std::vector<NeuralLine> *lines) {
  const size_t num_lines = lines->size();
  if (num_lines < kMinBodyLines) {
    return 0;
  }
  const float touch = std::max(kEdgePixels, kEdgeTouch * width);
  auto touches = [touch, width](const NeuralLine &line, int side) {
    return side == 0 ? line.left <= touch : line.right >= width - 1 - touch;
  };
  // The page itself goes from the left ends to the right ends of its long
  // lines.
  std::vector<float> heights, lefts, rights;
  for (const NeuralLine &line : *lines) {
    heights.push_back(line.bottom - line.top);
    if (line.right - line.left >= kBodyLineWidth * width && !touches(line, 0) &&
        !touches(line, 1)) {
      lefts.push_back(line.left);
      rights.push_back(line.right);
    }
  }
  if (lefts.size() < kMinBodyLines) {
    return 0;
  }
  std::sort(lefts.begin(), lefts.end());
  std::sort(rights.begin(), rights.end());
  // One line in a hundred may reach further than the page.
  const size_t skip = std::max<size_t>(1, lefts.size() / 100);
  const float body_left = lefts[skip];
  const float body_right = rights[rights.size() - 1 - skip];
  const float slack = kBodySlack * Median(heights);
  std::vector<bool> drop(num_lines, false);
  for (int side = 0; side < 2; ++side) {
    auto beside = [side, body_left, body_right, slack](const NeuralLine &line) {
      return side == 0 ? line.right <= body_left + slack
                       : line.left >= body_right - slack;
    };
    int strip_lines = 0;
    for (const NeuralLine &line : *lines) {
      if (beside(line) && touches(line, side) &&
          line.right - line.left >=
              kStripLineWidth * (line.bottom - line.top)) {
        ++strip_lines;
      }
    }
    // A wide part beside the long lines is a column of the page itself.
    if ((side == 0 ? body_left : width - body_right) > kMaxStripWidth * width) {
      continue;
    }
    const bool strip = strip_lines >= kMinStripLines;
    for (size_t i = 0; i < num_lines; ++i) {
      const NeuralLine &line = (*lines)[i];
      if (beside(line) && (strip || touches(line, side))) {
        drop[i] = true;
      }
    }
  }
  std::vector<NeuralLine> kept;
  kept.reserve(num_lines);
  for (size_t i = 0; i < num_lines; ++i) {
    if (!drop[i]) {
      kept.push_back(std::move((*lines)[i]));
    }
  }
  const int dropped = static_cast<int>(num_lines - kept.size());
  lines->swap(kept);
  return dropped;
}

// Height of an initial as a multiple of the height of a text line.
const float kMinInitialHeight = 1.5f;
const float kMaxInitialHeight = 12.0f;
// Width of an initial as a multiple of its height.
const float kMinInitialAspect = 0.5f;
const float kMaxInitialAspect = 1.7f;
// An initial of at least this many line heights has two lines beside it.
const float kInitialTwoLines = 3.2f;

int NeuralFindInitials(const std::vector<NeuralLine> &lines,
                       std::vector<NeuralImage> *images) {
  std::vector<float> heights;
  heights.reserve(lines.size());
  for (const NeuralLine &line : lines) {
    heights.push_back(line.bottom - line.top);
  }
  const float line_height = lines.empty() ? 0.0f : Median(heights);
  int num_initials = 0;
  for (NeuralImage &image : *images) {
    image.initial_line = -1;
    const float width = image.right - image.left;
    const float height = image.bottom - image.top;
    if (line_height <= 0.0f || height < kMinInitialHeight * line_height ||
        height > kMaxInitialHeight * line_height ||
        width < kMinInitialAspect * height ||
        width > kMaxInitialAspect * height) {
      continue;
    }
    // The first and the last of the lines which start at the right edge.
    int first = -1, last = -1, num_beside = 0;
    bool other_text = false;
    for (size_t i = 0; i < lines.size() && !other_text; ++i) {
      const NeuralLine &line = lines[i];
      const float y = (line.top + line.bottom) / 2;
      const float x = (line.left + line.right) / 2;
      if (y > image.top && y < image.bottom && x >= image.left &&
          x <= image.right) {
        // A line which lies inside the image is the letter or a scrap of
        // the picture, but a line which reaches out of it is text.
        other_text = line.left < image.left - line_height ||
                     line.right > image.right + line_height;
      } else if (y > image.top && y < image.bottom &&
                 line.right <= image.left + 0.5f * line_height &&
                 line.right > image.left - 4.0f * line_height) {
        // Text to the left of the image.
        other_text = true;
      } else if (y > image.top - 0.3f * line_height &&
                 y < image.bottom + 0.3f * line_height &&
                 line.left > image.right - line_height &&
                 line.left < image.right + 1.5f * line_height) {
        ++num_beside;
        if (first < 0 || line.top < lines[first].top) {
          first = static_cast<int>(i);
        }
        if (last < 0 || line.top > lines[last].top) {
          last = static_cast<int>(i);
        }
      }
    }
    if (other_text || num_beside < 1 ||
        (num_beside < 2 && height >= kInitialTwoLines * line_height)) {
      continue;
    }
    const float top_gap = lines[first].top - image.top;
    const float foot_gap = image.bottom - lines[last].bottom;
    const bool at_top = std::fabs(top_gap) <= line_height;
    const bool in_frame = top_gap > 0.0f && top_gap <= 0.5f * height &&
                          std::fabs(foot_gap) <= 0.75f * line_height &&
                          num_beside >= 2;
    if (at_top || in_frame) {
      image.initial_line = first;
      ++num_initials;
    }
  }
  return num_initials;
}

// Height and width of a plain initial as multiples of the height of a text
// line. No letter of the text is that high.
const float kMinPlainInitialHeight = 1.6f;
const float kMinPlainInitialWidth = 0.8f;
// Largest number of lines beside a plain initial.
const size_t kMaxPlainInitialLines = 12;
// The text above lines which end their block tells where the margin is if it
// is at most this many line heights above them and starts at most this many
// line heights further left.
const float kMaxMarginDistance = 8.0f;
const float kMaxMarginIndent = 6.0f;

int NeuralFindPlainInitials(const std::vector<NeuralLine> &lines, Pix *binary,
                            std::vector<NeuralImage> *images) {
  if (binary == nullptr || pixGetDepth(binary) != 1 || lines.size() < 3) {
    return 0;
  }
  std::vector<float> heights;
  heights.reserve(lines.size());
  for (const NeuralLine &line : lines) {
    heights.push_back(line.bottom - line.top);
  }
  const float line_height = Median(heights);
  if (line_height <= 0.0f) {
    return 0;
  }
  const int width = pixGetWidth(binary);
  const int height = pixGetHeight(binary);
  // Whether line b is the next line below line a in its block.
  auto below = [&lines, line_height](size_t a, size_t b) {
    return lines[b].block == lines[a].block && lines[b].top > lines[a].top &&
           lines[b].top < lines[a].bottom + line_height;
  };
  int num_initials = 0;
  for (size_t group = 0; group + 1 < lines.size(); ++group) {
    // The lines which start where this one starts, one below the other. A
    // letter with a slanted side moves the start a little from line to line.
    size_t last = group;
    float left = lines[group].left;
    while (last + 1 < lines.size() && below(last, last + 1) &&
           std::fabs(lines[last + 1].left - lines[group].left) <= line_height &&
           (std::fabs(lines[last + 1].left - lines[group].left) <=
                0.5f * line_height ||
            std::fabs(lines[last + 1].left - lines[last].left) <=
                0.5f * line_height)) {
      ++last;
      left = std::min(left, lines[last].left);
    }
    // The next line of the block, if it starts further left. The network may
    // take a part of the letter for the start of a line beside it, so that
    // the start goes left in steps: such lines are beside the letter, too.
    size_t next = last + 1;
    const bool indent = next < lines.size() && below(last, next) &&
                        left - lines[next].left >= line_height;
    if (indent) {
      while (next + 1 < lines.size() && below(next, next + 1) &&
             lines[next].left - lines[next + 1].left > 0.25f * line_height) {
        ++next;
      }
      last = next - 1;
    }
    if (last == group || last - group + 1 > kMaxPlainInitialLines) {
      continue;
    }
    float margin = 0.0f;
    if (indent) {
      if (lines[next].right <= left) {
        continue;
      }
      margin = lines[next].left;
    } else {
      // The lines end their block, or only a catchword follows. The nearest
      // text above them which starts further left tells where the margin is.
      if (next < lines.size() && below(last, next) &&
          lines[next].left < (lines[last].left + lines[last].right) / 2) {
        continue;
      }
      int above = -1;
      for (size_t i = 0; i < lines.size(); ++i) {
        const NeuralLine &line = lines[i];
        if ((line.top + line.bottom) / 2 < lines[group].top &&
            lines[group].top - line.bottom <=
                kMaxMarginDistance * line_height &&
            line.right > left && left - line.left >= line_height &&
            left - line.left <= kMaxMarginIndent * line_height &&
            (above < 0 || line.bottom > lines[above].bottom)) {
          above = static_cast<int>(i);
        }
      }
      if (above < 0) {
        continue;
      }
      margin = lines[above].left;
    }
    // The part of the page which holds the indent, with a margin.
    const int x0 =
        std::max(0, static_cast<int>(std::lround(margin - 0.3f * line_height)));
    const int x1 =
        std::min(width, static_cast<int>(std::lround(left + line_height)));
    const int y0 = std::max(
        0, static_cast<int>(std::lround(lines[group].top - line_height)));
    const int y1 = std::min(
        height,
        static_cast<int>(std::lround(lines[last].bottom + 0.5f * line_height)));
    if (x1 - x0 < 2 || y1 - y0 < 2) {
      continue;
    }
    Box *window = boxCreate(x0, y0, x1 - x0, y1 - y0);
    Pix *clipped = pixClipRectangle(binary, window, nullptr);
    boxDestroy(&window);
    Boxa *boxes = clipped != nullptr ? pixConnCompBB(clipped, 8) : nullptr;
    pixDestroy(&clipped);
    NeuralImage best;
    int best_area = 0;
    const int num_boxes = boxes != nullptr ? boxaGetCount(boxes) : 0;
    for (int i = 0; i < num_boxes; ++i) {
      l_int32 x, y, w, h;
      boxaGetBoxGeometry(boxes, i, &x, &y, &w, &h);
      if (h < kMinPlainInitialHeight * line_height ||
          w < kMinPlainInitialWidth * line_height ||
          x0 + x > left - 0.5f * line_height) {
        continue;
      }
      // A part which reaches the edge belongs to something else, and one
      // which reaches the right edge is joined to the text.
      if (x == 0 || y == 0 || x + w == x1 - x0 || y + h == y1 - y0) {
        continue;
      }
      if (y0 + y > lines[group].top + 0.6f * line_height ||
          y0 + y + h > lines[last].bottom + 0.4f * line_height ||
          w > kMaxInitialAspect * h || h > 2.5f * w) {
        continue;
      }
      // A letter of a large word, which is a line of its own, is no initial:
      // that line holds its centre and most of it. A line beside an initial
      // may start within it.
      const float center_x = x0 + x + 0.5f * w;
      const float center_y = y0 + y + 0.5f * h;
      bool in_line = false;
      for (const NeuralLine &line : lines) {
        const float overlap_x = std::min<float>(x0 + x + w, line.right) -
                                std::max<float>(x0 + x, line.left);
        const float overlap_y = std::min<float>(y0 + y + h, line.bottom) -
                                std::max<float>(y0 + y, line.top);
        if (center_x > line.left && center_x < line.right &&
            center_y > line.top && center_y < line.bottom &&
            overlap_x * overlap_y > 0.5f * w * h &&
            line.right - line.left > 1.5f * w) {
          in_line = true;
          break;
        }
      }
      if (in_line) {
        continue;
      }
      if (w * h > best_area) {
        best_area = w * h;
        best.left = x0 + x;
        best.top = y0 + y;
        best.right = x0 + x + w;
        best.bottom = y0 + y + h;
      }
    }
    boxaDestroy(&boxes);
    bool is_image = best_area == 0;
    for (size_t i = 0; i < images->size() && !is_image; ++i) {
      const NeuralImage &image = (*images)[i];
      is_image = best.left < image.right && best.right > image.left &&
                 best.top < image.bottom && best.bottom > image.top;
    }
    if (!is_image) {
      best.initial_line = static_cast<int>(group);
      images->push_back(best);
      ++num_initials;
    }
  }
  return num_initials;
}

bool NeuralLineFinder::FindLines(Pix *pix, std::vector<NeuralLine> *lines,
                                 float min_mask_fraction,
                                 std::vector<NeuralImage> *images) const {
  lines->clear();
  if (images != nullptr) {
    images->clear();
  }
  last_mask_fraction_ = 0.0f;
  last_joined_ = 0;
  last_dropped_ = 0;
  if (pix == nullptr || !net_.loaded()) {
    return false;
  }
  Pix *grey = nullptr;
  if (pixGetColormap(pix) != nullptr) {
    grey = pixRemoveColormap(pix, REMOVE_CMAP_TO_GRAYSCALE);
  } else if (pixGetDepth(pix) == 32) {
    grey = pixConvertRGBToGray(pix, 0.299f, 0.587f, 0.114f);
  } else {
    grey = pixConvertTo8(pix, 0);
  }
  if (grey == nullptr || pixGetDepth(grey) != 8) {
    pixDestroy(&grey);
    return false;
  }
  const int width = pixGetWidth(grey);
  const int height = pixGetHeight(grey);
  const float core = kCoreThickness * net_.line_height();
  // First pass: only the thickness of the line cores is of interest.
  const float scale1 =
      std::min(1.0f, kFirstPassSize / std::max(width, height)) * 0.5f;
  std::vector<NeuralComponent> components;
  bool ok = Components(grey, scale1, &components, nullptr);
  double mask_area = 0.0;
  for (const NeuralComponent &comp : components) {
    mask_area += comp.area;
  }
  last_mask_fraction_ = static_cast<float>(
      mask_area / (static_cast<double>(scale1) * scale1 * width * height));
  if (ok && last_mask_fraction_ < min_mask_fraction) {
    pixDestroy(&grey);
    return true;
  }
  const float scale = NeuralSecondScale(components, width, scale1, core);
  last_scale_ = scale;
  std::vector<NeuralComponent> image_components;
  ok = ok && Components(grey, scale, &components,
                        images != nullptr ? &image_components : nullptr);
  if (!ok) {
    pixDestroy(&grey);
    return false;
  }
  // The components of the images are in squares of kNeuralImageCell pixels.
  const float min_image_size =
      kMinImageSize * net_.line_height() / kNeuralImageCell;
  const float cell = kNeuralImageCell / scale;
  for (const NeuralComponent &comp : image_components) {
    const float comp_width = comp.right - comp.left;
    const float comp_height = comp.bottom - comp.top;
    if (comp_width >= min_image_size && comp_height >= min_image_size &&
        comp.area >= kMinImageFill * comp_width * comp_height) {
      NeuralImage image;
      image.left = comp.left * cell;
      image.top = comp.top * cell;
      image.right = std::min<float>(comp.right * cell, width);
      image.bottom = std::min<float>(comp.bottom * cell, height);
      images->push_back(image);
    }
  }
  if (images != nullptr) {
    NeuralFitImages(grey,
                    static_cast<int>(kImageGrowth * net_.line_height() / scale),
                    images);
  }
  for (const NeuralComponent &comp : components) {
    const int comp_width = comp.right - comp.left;
    const float thick = static_cast<float>(comp.area) / comp_width;
    // Undo the shrinking of the line in the training data.
    const float grow_v = kGrowVertical * thick;
    const float grow_h = kGrowHorizontal * thick;
    const int num_points = std::max(2, comp_width / kPointStep + 1);
    NeuralLine line;
    int last_col = -1;
    for (int i = 0; i < num_points; ++i) {
      const int col = std::min(
          comp_width - 1,
          static_cast<int>(std::nearbyint(
              static_cast<double>(i) * (comp_width - 1) / (num_points - 1))));
      if (col == last_col || comp.col_bottom[col] < 0) {
        continue;
      }
      last_col = col;
      float x = comp.left + col + 0.5f;
      if (i == 0) {
        x -= grow_h + 0.5f;
      }
      if (i == num_points - 1) {
        x += grow_h + 0.5f;
      }
      line.x.push_back(x / scale);
      line.upper.push_back((comp.col_top[col] - grow_v) / scale);
      line.lower.push_back((comp.col_bottom[col] + grow_v) / scale);
    }
    if (line.x.size() < 2) {
      continue;
    }
    line.left = line.x.front();
    line.right = line.x.back();
    line.top = *std::min_element(line.upper.begin(), line.upper.end());
    line.bottom = *std::max_element(line.lower.begin(), line.lower.end());
    lines->push_back(std::move(line));
  }
  last_joined_ = NeuralJoinLines(grey, lines);
  NeuralDropFaintLines(grey, lines);
  if (images != nullptr) {
    NeuralDropPictureLines(*images, net_.line_height() / scale, lines);
  }
  if (drop_edge_lines_) {
    last_dropped_ = NeuralDropEdgeLines(width, lines);
  }
  const std::vector<int> order = NeuralOrderLines(lines, grey);
  pixDestroy(&grey);
  std::vector<NeuralLine> sorted;
  sorted.reserve(lines->size());
  for (int i : order) {
    sorted.push_back(std::move((*lines)[i]));
  }
  lines->swap(sorted);
  if (images != nullptr) {
    NeuralFindInitials(*lines, images);
  }
  return true;
}

} // namespace tesseract
