// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "neurallines.h"

#include "include_gunit.h"

#include <allheaders.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <locale>
#include <string>
#include <vector>

namespace tesseract {

// Channels of the four stages of the small test network.
const int kChannels[4] = {2, 3, 4, 5};

// Returns the layers of a network whose weights are all zero, so that its
// output is the bias of the last layer everywhere.
static std::vector<NeuralConv> ConstantLayers(float output) {
  const int *c = kChannels;
  // Output channels, input channels and step of each convolution.
  const int shape[18][3] = {
      {c[0], 1, 2},           {c[0], c[0], 1},        {c[1], c[0], 2},
      {c[1], c[1], 1},        {c[2], c[1], 2},        {c[2], c[2], 1},
      {c[2], c[2], 1},        {c[3], c[2], 2},        {c[3], c[3], 1},
      {c[3], c[3], 1},        {c[2], c[3] + c[2], 1}, {c[2], c[2], 1},
      {c[1], c[2] + c[1], 1}, {c[1], c[1], 1},        {c[0], c[1] + c[0], 1},
      {c[0], c[0], 1},        {c[0], c[0], 1},        {1, c[0], 1}};
  std::vector<NeuralConv> layers(18);
  for (int i = 0; i < 18; ++i) {
    NeuralConv &conv = layers[i];
    conv.out_channels = shape[i][0];
    conv.in_channels = shape[i][1];
    conv.stride = shape[i][2];
    conv.kernel = i == 17 ? 1 : 3;
    conv.relu = i != 17;
    conv.weights.assign(static_cast<size_t>(conv.out_channels) *
                            conv.in_channels * conv.kernel * conv.kernel,
                        0.0f);
    conv.bias.assign(conv.out_channels, 0.0f);
  }
  layers[17].bias[0] = output;
  return layers;
}

// Writes the layers in the format of the model file. Version 3 has the
// weights as 8 bit integers, and full_scales if that is not empty.
static void WriteModel(const std::string &filename,
                       const std::vector<NeuralConv> &layers,
                       size_t max_bytes = static_cast<size_t>(-1),
                       int version = 1,
                       const std::vector<float> &full_scales = {}) {
  std::string data = "TessNLin";
  auto add32 = [&data](uint32_t v) {
    for (int i = 0; i < 4; ++i) {
      data += static_cast<char>((v >> (8 * i)) & 0xff);
    }
  };
  auto add_float = [&add32](float f) {
    uint32_t v;
    memcpy(&v, &f, 4);
    add32(v);
  };
  add32(version);
  add_float(16.0f);
  add32(layers.size());
  for (const NeuralConv &conv : layers) {
    add32(conv.out_channels);
    add32(conv.in_channels);
    add32(conv.kernel);
    add32(conv.stride);
    add32(conv.relu);
    if (version == 3) {
      // For each output the largest weight becomes 127.
      const size_t num_in = conv.weights.size() / conv.out_channels;
      std::vector<float> factors(conv.out_channels, 1.0f);
      for (int oc = 0; oc < conv.out_channels; ++oc) {
        float max_abs = 0.0f;
        for (size_t j = 0; j < num_in; ++j) {
          max_abs = std::max(max_abs, std::fabs(conv.weights[oc * num_in + j]));
        }
        if (max_abs > 0.0f) {
          factors[oc] = max_abs / 127;
        }
        add_float(factors[oc]);
      }
      for (size_t j = 0; j < conv.weights.size(); ++j) {
        data += static_cast<char>(
            std::lround(conv.weights[j] / factors[j / num_in]));
      }
    } else {
      for (float w : conv.weights) {
        add_float(w);
      }
    }
    for (float b : conv.bias) {
      add_float(b);
    }
  }
  if (version == 3) {
    add32(full_scales.size());
    for (float scale : full_scales) {
      add_float(scale);
    }
  }
  FILE *fp = fopen(filename.c_str(), "wb");
  ASSERT_NE(fp, nullptr);
  const size_t size = std::min(data.size(), max_bytes);
  ASSERT_EQ(fwrite(data.data(), 1, size, fp), size);
  fclose(fp);
}

static NeuralLine MakeLine(float left, float top, float right, float bottom) {
  NeuralLine line;
  line.x = {left, right};
  line.upper = {top, top};
  line.lower = {bottom, bottom};
  line.left = left;
  line.top = top;
  line.right = right;
  line.bottom = bottom;
  return line;
}

// A line which rises (negative) or falls by slope from left to right.
static NeuralLine MakeSlantedLine(float left, float top, float right,
                                  float bottom, float slope) {
  NeuralLine line = MakeLine(left, top, right, bottom);
  const float shift = slope * (right - left);
  line.upper[1] += shift;
  line.lower[1] += shift;
  line.top = std::min(line.upper[0], line.upper[1]);
  line.bottom = std::max(line.lower[0], line.lower[1]);
  return line;
}

class NeuralLinesTest : public testing::Test {
protected:
  void SetUp() override {
    std::locale::global(std::locale(""));
    file::MakeTmpdir();
  }
  std::string TmpName(const char *name) {
    return std::string(FLAGS_test_tmpdir) + "/" + name;
  }
};

// A 3x3 convolution uses the neighbours with zero padding, adds the bias and
// cuts negative values.
TEST_F(NeuralLinesTest, Convolution) {
  NeuralPlanes input(1, 3, 4);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) {
      input.Row(0, y)[x] = y * 4 + x + 1; // 1 .. 12
    }
  }
  NeuralConv conv;
  conv.out_channels = 2;
  conv.in_channels = 1;
  conv.weights = {0, 0, 0, 0, 1, 0, 0, 0, 0,  // the pixel itself
                  1, 1, 1, 1, 1, 1, 1, 1, 1}; // the sum of the 3x3 area
  conv.bias = {-6.0f, 0.5f};
  NeuralPlanes output;
  conv.Forward({&input}, &output);
  ASSERT_EQ(output.channels(), 2);
  ASSERT_EQ(output.height(), 3);
  ASSERT_EQ(output.width(), 4);
  EXPECT_FLOAT_EQ(output.Row(0, 0)[0], 0.0f); // 1 - 6, cut
  EXPECT_FLOAT_EQ(output.Row(0, 1)[2], 1.0f); // 7 - 6
  EXPECT_FLOAT_EQ(output.Row(0, 2)[3], 6.0f); // 12 - 6
  EXPECT_FLOAT_EQ(output.Row(1, 0)[0], 1 + 2 + 5 + 6 + 0.5f);
  EXPECT_FLOAT_EQ(output.Row(1, 1)[1],
                  1 + 2 + 3 + 5 + 6 + 7 + 9 + 10 + 11 + 0.5f);
  EXPECT_FLOAT_EQ(output.Row(1, 2)[3], 7 + 8 + 11 + 12 + 0.5f);
  // The border of the result stays zero: it is the padding of the next layer.
  EXPECT_FLOAT_EQ(output.Row(1, -1)[0], 0.0f);
  EXPECT_FLOAT_EQ(output.Row(1, 3)[3], 0.0f);
  EXPECT_FLOAT_EQ(output.Row(1, 1)[-1], 0.0f);
  EXPECT_FLOAT_EQ(output.Row(1, 1)[4], 0.0f);
}

// With a step of 2 the result has half the size, and the area of an output
// pixel has its centre at the even input pixels.
TEST_F(NeuralLinesTest, ConvolutionStep2) {
  NeuralPlanes input(1, 4, 4);
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 4; ++x) {
      input.Row(0, y)[x] = y * 4 + x + 1; // 1 .. 16
    }
  }
  NeuralConv conv;
  conv.out_channels = 1;
  conv.in_channels = 1;
  conv.stride = 2;
  conv.relu = false;
  conv.weights = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  conv.bias = {0.0f};
  NeuralPlanes output;
  conv.Forward({&input}, &output);
  ASSERT_EQ(output.height(), 2);
  ASSERT_EQ(output.width(), 2);
  EXPECT_FLOAT_EQ(output.Row(0, 0)[0], 1 + 2 + 5 + 6);
  EXPECT_FLOAT_EQ(output.Row(0, 0)[1], 2 + 3 + 4 + 6 + 7 + 8);
  EXPECT_FLOAT_EQ(output.Row(0, 1)[0], 5 + 6 + 9 + 10 + 13 + 14);
  EXPECT_FLOAT_EQ(output.Row(0, 1)[1], 6 + 7 + 8 + 10 + 11 + 12 + 14 + 15 + 16);
}

// Two inputs count as one input with the channels of both, and more than
// four output channels give the same values as the first four.
TEST_F(NeuralLinesTest, ConvolutionTwoInputs) {
  NeuralPlanes first(1, 2, 2), second(2, 2, 2);
  first.Row(0, 0)[0] = 1.0f;
  second.Row(0, 0)[0] = 10.0f;
  second.Row(1, 0)[0] = 100.0f;
  NeuralConv conv;
  conv.out_channels = 6;
  conv.in_channels = 3;
  conv.kernel = 1;
  conv.relu = false;
  for (int oc = 0; oc < 6; ++oc) {
    conv.weights.push_back(1.0f);
    conv.weights.push_back(2.0f);
    conv.weights.push_back(oc);
  }
  conv.bias.assign(6, 0.0f);
  NeuralPlanes output;
  conv.Forward({&first, &second}, &output);
  for (int oc = 0; oc < 6; ++oc) {
    EXPECT_FLOAT_EQ(output.Row(oc, 0)[0], 1 + 2 * 10 + oc * 100) << oc;
    EXPECT_FLOAT_EQ(output.Row(oc, 1)[1], 0.0f) << oc;
  }
}

TEST_F(NeuralLinesTest, Upsample) {
  NeuralPlanes input(1, 1, 3);
  input.Row(0, 0)[0] = 0.0f;
  input.Row(0, 0)[1] = 4.0f;
  input.Row(0, 0)[2] = 8.0f;
  NeuralPlanes output;
  NeuralUpsample2(input, &output);
  ASSERT_EQ(output.height(), 2);
  ASSERT_EQ(output.width(), 6);
  const float expected[6] = {0.0f, 1.0f, 3.0f, 5.0f, 7.0f, 8.0f};
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 6; ++x) {
      EXPECT_FLOAT_EQ(output.Row(0, y)[x], expected[x]) << y << "," << x;
    }
  }
}

// Pixels which touch at an edge are one component, pixels which touch only
// at a corner are not.
TEST_F(NeuralLinesTest, Components) {
  const int width = 7, height = 4;
  const char *rows[height] = {
      "X.X...X",
      "X.X..X.",
      "XXX....",
      "......X",
  };
  std::vector<uint8_t> mask;
  for (const char *row : rows) {
    for (int x = 0; x < width; ++x) {
      mask.push_back(row[x] == 'X');
    }
  }
  std::vector<NeuralComponent> components;
  NeuralFindComponents(mask, height, width, &components);
  ASSERT_EQ(components.size(), 4u);
  // The U: both arms were separate until the last row joined them.
  EXPECT_EQ(components[0].left, 0);
  EXPECT_EQ(components[0].right, 3);
  EXPECT_EQ(components[0].top, 0);
  EXPECT_EQ(components[0].bottom, 3);
  EXPECT_EQ(components[0].area, 7);
  EXPECT_EQ(components[0].col_top, std::vector<int>({0, 2, 0}));
  EXPECT_EQ(components[0].col_bottom, std::vector<int>({3, 3, 3}));
  EXPECT_EQ(components[1].left, 6);
  EXPECT_EQ(components[1].area, 1);
  EXPECT_EQ(components[2].left, 5);
  EXPECT_EQ(components[2].top, 1);
  EXPECT_EQ(components[3].top, 3);
}

// Two columns under a heading which spans both: the heading first, then the
// left column from top to bottom, then the right column.
TEST_F(NeuralLinesTest, ReadingOrder) {
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(600, 100, 1000, 130)); // 0: right column, line 1
  lines.push_back(MakeLine(100, 140, 500, 170));  // 1: left column, line 2
  lines.push_back(MakeLine(100, 20, 1000, 60));   // 2: heading
  lines.push_back(MakeLine(600, 140, 1000, 170)); // 3: right column, line 2
  lines.push_back(MakeLine(100, 100, 500, 130));  // 4: left column, line 1
  lines.push_back(MakeLine(100, 180, 500, 210));  // 5: left column, line 3
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({2, 4, 1, 5, 0, 3}));
  // Three blocks: the heading and the two columns.
  EXPECT_EQ(lines[4].block, lines[1].block);
  EXPECT_EQ(lines[1].block, lines[5].block);
  EXPECT_EQ(lines[0].block, lines[3].block);
  EXPECT_NE(lines[2].block, lines[4].block);
  EXPECT_NE(lines[2].block, lines[0].block);
  EXPECT_NE(lines[4].block, lines[0].block);
}

// Returns a white page of 600 x 200 pixels.
static Pix *WhitePage() {
  Pix *pix = pixCreate(600, 200, 8);
  pixSetAll(pix);
  return pix;
}

// Draws text as strokes of 2 pixels every 6 pixels from left to right in the
// rows from top to bottom, in black or with the given grey level.
static void DrawText(Pix *pix, int left, int right, int top, int bottom,
                     int level = 0) {
  for (int x = left; x + 2 <= right; x += 6) {
    for (int y = top; y < bottom; ++y) {
      pixSetPixel(pix, x, y, level);
      pixSetPixel(pix, x + 1, y, level);
    }
  }
}

// A number at the end of a line is a piece of that row: it does not end the
// block above it, and it belongs to the block.
TEST_F(NeuralLinesTest, BlockWithPieceOfRow) {
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 100, 500, 130)); // 0: line 1
  lines.push_back(MakeLine(430, 142, 500, 168)); // 1: number after line 2
  lines.push_back(MakeLine(100, 140, 400, 170)); // 2: line 2
  lines.push_back(MakeLine(100, 180, 500, 210)); // 3: line 3
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({0, 2, 1, 3}));
  EXPECT_EQ(lines[0].block, 0);
  EXPECT_EQ(lines[1].block, 0);
  EXPECT_EQ(lines[2].block, 0);
  EXPECT_EQ(lines[3].block, 0);
}

// A label and its number between two wide lines are one row of a table: they
// do not end the block, although each of them is wide enough for a column.
TEST_F(NeuralLinesTest, BlockWithRowOfTwoPieces) {
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 100, 500, 130)); // 0: line 1
  lines.push_back(MakeLine(380, 136, 500, 170)); // 1: number of row 2
  lines.push_back(MakeLine(100, 140, 230, 170)); // 2: label of row 2
  lines.push_back(MakeLine(100, 180, 500, 210)); // 3: line 3
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({0, 2, 1, 3}));
  for (const auto &line : lines) {
    EXPECT_EQ(line.block, 0);
  }
  // The last row of a table is such a row as well.
  lines.pop_back();
  NeuralOrderLines(&lines);
  for (const auto &line : lines) {
    EXPECT_EQ(line.block, 0);
  }
}

// Two rows of such pieces are two columns: blocks of their own between the
// wide lines.
TEST_F(NeuralLinesTest, BlocksOfTwoShortColumns) {
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 100, 500, 130)); // 0: line 1
  lines.push_back(MakeLine(100, 140, 230, 170)); // 1: left column, line 1
  lines.push_back(MakeLine(380, 140, 500, 170)); // 2: right column, line 1
  lines.push_back(MakeLine(100, 180, 230, 210)); // 3: left column, line 2
  lines.push_back(MakeLine(380, 180, 500, 210)); // 4: right column, line 2
  lines.push_back(MakeLine(100, 220, 500, 250)); // 5: line 4
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({0, 1, 3, 2, 4, 5}));
  EXPECT_EQ(lines[1].block, lines[3].block);
  EXPECT_EQ(lines[2].block, lines[4].block);
  EXPECT_NE(lines[0].block, lines[1].block);
  EXPECT_NE(lines[1].block, lines[2].block);
  EXPECT_NE(lines[5].block, lines[1].block);
  EXPECT_NE(lines[5].block, lines[2].block);
  EXPECT_NE(lines[5].block, lines[0].block);
}

// On a slanted page the boxes of the lines of a block overlap by more than
// half, and the block is still one block. It ends at a gap.
TEST_F(NeuralLinesTest, BlocksOfSlantedPage) {
  for (float slope : {0.15f, -0.15f}) {
    std::vector<NeuralLine> lines;
    for (int i = 0; i < 9; ++i) {
      // Lines 30 high every 40 pixels, a gap of 50 pixels more after six.
      const float top = 100 + 40 * i + (i < 6 ? 0 : 50);
      lines.push_back(MakeSlantedLine(100, top, 500, top + 30, slope));
    }
    // The boxes of the first and the third line overlap as well.
    EXPECT_GT(lines[0].bottom, lines[2].top);
    const std::vector<int> order = NeuralOrderLines(&lines);
    EXPECT_EQ(order, std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8}));
    for (int i = 0; i < 9; ++i) {
      EXPECT_EQ(lines[i].block, i < 6 ? 0 : 1) << "line " << i;
    }
  }
}

// The pieces of a row of a slanted page lie on different levels: the box of
// the number at the end of row 2 lies beside row 3.
TEST_F(NeuralLinesTest, RowOfPiecesOnSlantedPage) {
  const float slope = 0.15f;
  auto at = [slope](float left, float top, float right, float bottom) {
    const float shift = slope * (left - 100);
    return MakeSlantedLine(left, top + shift, right, bottom + shift, slope);
  };
  std::vector<NeuralLine> lines;
  lines.push_back(at(100, 100, 500, 130)); // 0: line 1
  lines.push_back(at(380, 140, 500, 170)); // 1: number of row 2
  lines.push_back(at(100, 140, 230, 170)); // 2: label of row 2
  lines.push_back(at(100, 180, 500, 210)); // 3: line 3
  lines.push_back(at(100, 220, 500, 250)); // 4: line 4
  EXPECT_GT(lines[1].top, lines[3].top);
  EXPECT_LT(lines[1].bottom, lines[3].bottom);
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({0, 2, 1, 3, 4}));
  for (const auto &line : lines) {
    EXPECT_EQ(line.block, 0);
  }
}

// Lines which follow each other may overlap by more than half, on a warped
// page for example. They are no rows of pieces, and they stay in their order.
TEST_F(NeuralLinesTest, ReadingOrderOfOverlappingLines) {
  std::vector<NeuralLine> lines;
  for (int i = 0; i < 6; ++i) {
    lines.push_back(MakeLine(100, 100 + 20 * i, 500, 150 + 20 * i));
  }
  const std::vector<int> order = NeuralOrderLines(&lines);
  EXPECT_EQ(order, std::vector<int>({0, 1, 2, 3, 4, 5}));
}

// A piece beside a block, outside its width, stays a block of its own.
TEST_F(NeuralLinesTest, BlockWithoutLineBeside) {
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 100, 500, 130));
  lines.push_back(MakeLine(100, 140, 500, 170));
  lines.push_back(MakeLine(100, 180, 500, 210));
  lines.push_back(MakeLine(560, 142, 640, 168));
  NeuralOrderLines(&lines);
  EXPECT_EQ(lines[0].block, lines[1].block);
  EXPECT_EQ(lines[1].block, lines[2].block);
  EXPECT_NE(lines[3].block, lines[1].block);
}

// A horizontal rule between two lines ends the block, text does not.
TEST_F(NeuralLinesTest, BlockEndsAtRule) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 545, 55, 75);
  DrawText(pix, 55, 545, 95, 115);
  DrawText(pix, 55, 545, 135, 155);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 550, 80));
  lines.push_back(MakeLine(50, 90, 550, 120));
  lines.push_back(MakeLine(50, 130, 550, 160));
  NeuralOrderLines(&lines, pix);
  EXPECT_EQ(lines[0].block, lines[1].block);
  EXPECT_EQ(lines[1].block, lines[2].block);
  // The rule leans by a pixel.
  for (int x = 40; x < 560; ++x) {
    const int y = 84 + (x - 40) / 260;
    pixSetPixel(pix, x, y, 0);
    pixSetPixel(pix, x, y + 1, 0);
  }
  NeuralOrderLines(&lines, pix);
  EXPECT_NE(lines[0].block, lines[1].block);
  EXPECT_EQ(lines[1].block, lines[2].block);
  // Without the image the rule is not seen.
  NeuralOrderLines(&lines);
  EXPECT_EQ(lines[0].block, lines[1].block);
  pixDestroy(&pix);
}

// A line which the network cut in two although its text has no gap.
TEST_F(NeuralLinesTest, JoinLines) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 545, 55, 75);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(290, 50, 550, 80));
  lines.push_back(MakeLine(50, 50, 300, 80));
  EXPECT_EQ(NeuralJoinLines(pix, &lines), 1);
  ASSERT_EQ(lines.size(), 1u);
  EXPECT_FLOAT_EQ(lines[0].left, 50.0f);
  EXPECT_FLOAT_EQ(lines[0].right, 550.0f);
  EXPECT_FLOAT_EQ(lines[0].top, 50.0f);
  EXPECT_FLOAT_EQ(lines[0].bottom, 80.0f);
  EXPECT_TRUE(std::is_sorted(lines[0].x.begin(), lines[0].x.end()));
  pixDestroy(&pix);
}

// Two lines with a white gap between their text stay two lines.
TEST_F(NeuralLinesTest, JoinLinesNotOverGap) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 280, 55, 75);
  DrawText(pix, 310, 545, 55, 75);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 300, 80));
  lines.push_back(MakeLine(290, 50, 550, 80));
  EXPECT_EQ(NeuralJoinLines(pix, &lines), 0);
  EXPECT_EQ(lines.size(), 2u);
  pixDestroy(&pix);
}

// Two cells of a table with a vertical rule between them stay two lines.
TEST_F(NeuralLinesTest, JoinLinesNotOverRule) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 545, 55, 75);
  for (int y = 10; y < 130; ++y) {
    pixSetPixel(pix, 294, y, 96);
    pixSetPixel(pix, 295, y, 96);
  }
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 300, 80));
  lines.push_back(MakeLine(290, 50, 550, 80));
  EXPECT_EQ(NeuralJoinLines(pix, &lines), 0);
  EXPECT_EQ(lines.size(), 2u);
  pixDestroy(&pix);
}

// A row is not joined where the row above it has a gap: a column of a table.
TEST_F(NeuralLinesTest, JoinLinesNotInColumn) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 285, 55, 75);
  DrawText(pix, 305, 545, 55, 75);
  DrawText(pix, 55, 545, 95, 115);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 285, 80));
  lines.push_back(MakeLine(305, 50, 550, 80));
  lines.push_back(MakeLine(50, 90, 295, 120));
  lines.push_back(MakeLine(290, 90, 550, 120));
  EXPECT_EQ(NeuralJoinLines(pix, &lines), 0);
  EXPECT_EQ(lines.size(), 4u);
  // Without the row above, the two lines are joined.
  lines.erase(lines.begin(), lines.begin() + 2);
  EXPECT_EQ(NeuralJoinLines(pix, &lines), 1);
  EXPECT_EQ(lines.size(), 1u);
  pixDestroy(&pix);
}

// Twelve lines of a page in an image which is 1000 pixels wide.
static std::vector<NeuralLine> PageLines(float left, float right) {
  std::vector<NeuralLine> lines;
  for (int i = 0; i < 12; ++i) {
    lines.push_back(MakeLine(left, 50 + 40 * i, right, 80 + 40 * i));
  }
  return lines;
}

// The lines of a strip of the neighbouring page are dropped, and a line which
// the edge of the image cuts, but not a note in the margin.
TEST_F(NeuralLinesTest, DropEdgeLines) {
  std::vector<NeuralLine> lines = PageLines(100, 900);
  for (int i = 0; i < 4; ++i) {
    lines.push_back(MakeLine(0, 50 + 40 * i, 60, 80 + 40 * i));
  }
  lines.push_back(MakeLine(20, 300, 70, 330));
  lines.push_back(MakeLine(930, 50, 1000, 80));
  lines.push_back(MakeLine(920, 200, 960, 230));
  EXPECT_EQ(NeuralDropEdgeLines(1000, &lines), 6);
  ASSERT_EQ(lines.size(), 13u);
  for (size_t i = 0; i < 12; ++i) {
    EXPECT_FLOAT_EQ(lines[i].left, 100.0f);
  }
  EXPECT_FLOAT_EQ(lines[12].left, 920.0f);
  EXPECT_EQ(NeuralDropEdgeLines(1000, &lines), 0);
}

// Adds count components of the given length and thickness.
static void AddComponents(int count, int length, int thickness,
                          std::vector<NeuralComponent> *components) {
  for (int i = 0; i < count; ++i) {
    NeuralComponent comp;
    comp.left = 100;
    comp.right = comp.left + length;
    comp.top = 20 * static_cast<int>(components->size());
    comp.bottom = comp.top + thickness;
    comp.area = length * thickness;
    components->push_back(comp);
  }
}

TEST_F(NeuralLinesTest, SecondScale) {
  // Nothing found: the scale of the first pass, within the limits.
  std::vector<NeuralComponent> components;
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.5f);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.05f, 6.4f), 0.1f);
  // Lines which are alike: their cores get the wanted thickness.
  AddComponents(30, 400, 4, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.8f);
  // Small text is enlarged up to the limit.
  components.clear();
  AddComponents(30, 400, 2, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 1.5f);
  // A few short lines among long ones do not change the result.
  components.clear();
  AddComponents(30, 400, 4, &components);
  AddComponents(10, 40, 2, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.8f);
}

TEST_F(NeuralLinesTest, SecondScaleOfPictures) {
  // The many scraps of a picture do not outvote the few lines of a title.
  std::vector<NeuralComponent> components;
  AddComponents(100, 10, 2, &components);
  AddComponents(5, 400, 16, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.2f);
  // Scraps alone do not enlarge the page.
  components.clear();
  AddComponents(15, 20, 2, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.5f);
  // They may still make it smaller.
  components.clear();
  AddComponents(15, 20, 16, &components);
  EXPECT_FLOAT_EQ(NeuralSecondScale(components, 2000, 0.5f, 6.4f), 0.2f);
}

TEST_F(NeuralLinesTest, DropPictureLines) {
  // A picture of 1000 pixels width on a page with lines of 40 pixels height.
  std::vector<NeuralImage> images(1);
  images[0].left = 100;
  images[0].top = 100;
  images[0].right = 1100;
  images[0].bottom = 900;
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(200, 200, 800, 240));   // 0: text of a banner
  lines.push_back(MakeLine(300, 400, 360, 420));   // scrap
  lines.push_back(MakeLine(500, 500, 590, 540));   // scrap
  lines.push_back(MakeLine(600, 600, 720, 640));   // 1: three line heights
  lines.push_back(MakeLine(1200, 300, 1260, 340)); // 2: beside the picture
  lines.push_back(MakeLine(1050, 700, 1130, 740)); // scrap, partly outside
  lines.push_back(MakeLine(1080, 800, 1160, 840)); // 3: mostly outside
  lines.push_back(MakeLine(420, 245, 500, 283));   // 4: last word of the text
  lines.push_back(MakeLine(640, 245, 720, 260));   // thin scrap below the text
  lines.push_back(MakeLine(240, 320, 320, 360));   // scrap far below the text
  lines.push_back(MakeLine(760, 245, 840, 285));   // 5: half below the text
  lines.push_back(MakeLine(770, 150, 850, 190));   // less than half above it
  EXPECT_EQ(NeuralDropPictureLines(images, 40.0f, &lines), 6);
  ASSERT_EQ(lines.size(), 6u);
  EXPECT_FLOAT_EQ(lines[0].left, 200.0f);
  EXPECT_FLOAT_EQ(lines[1].left, 600.0f);
  EXPECT_FLOAT_EQ(lines[2].left, 1200.0f);
  EXPECT_FLOAT_EQ(lines[3].left, 1080.0f);
  EXPECT_FLOAT_EQ(lines[4].left, 420.0f);
  EXPECT_FLOAT_EQ(lines[5].left, 760.0f);
  // A short line in a small image stays: it is a tenth of its width or more.
  images[0].right = 500;
  lines.clear();
  lines.push_back(MakeLine(300, 400, 360, 420));
  lines.push_back(MakeLine(200, 500, 239, 520));
  // And so does a shorter one below it, but not one below that.
  lines.push_back(MakeLine(310, 423, 345, 441));
  lines.push_back(MakeLine(315, 444, 340, 462));
  EXPECT_EQ(NeuralDropPictureLines(images, 40.0f, &lines), 2);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_FLOAT_EQ(lines[0].left, 300.0f);
  EXPECT_FLOAT_EQ(lines[1].left, 310.0f);
  // Without images nothing is removed.
  images.clear();
  EXPECT_EQ(NeuralDropPictureLines(images, 40.0f, &lines), 0);
  EXPECT_EQ(lines.size(), 2u);
}

// A line with a third of the contrast of the text of the page shows through
// from the other side of the leaf and is removed.
TEST_F(NeuralLinesTest, DropFaintLines) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 545, 55, 75);
  DrawText(pix, 55, 545, 95, 115);
  DrawText(pix, 55, 545, 135, 155, 170);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 550, 80));
  lines.push_back(MakeLine(50, 130, 550, 160));
  lines.push_back(MakeLine(50, 90, 550, 120));
  EXPECT_EQ(NeuralDropFaintLines(pix, &lines), 1);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_FLOAT_EQ(lines[0].top, 50.0f);
  EXPECT_FLOAT_EQ(lines[1].top, 90.0f);
  // Text with half of the contrast stays: pale ink, a pencil, a stamp.
  DrawText(pix, 55, 545, 135, 155, 120);
  lines.push_back(MakeLine(50, 130, 550, 160));
  EXPECT_EQ(NeuralDropFaintLines(pix, &lines), 0);
  EXPECT_EQ(lines.size(), 3u);
  pixDestroy(&pix);
}

// A page where most of the text is faint keeps it beside a short dark line.
TEST_F(NeuralLinesTest, DropFaintLinesKeepsFaintPage) {
  Pix *pix = WhitePage();
  DrawText(pix, 55, 545, 55, 75, 170);
  DrawText(pix, 55, 545, 95, 115, 170);
  DrawText(pix, 55, 155, 135, 155);
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(50, 50, 550, 80));
  lines.push_back(MakeLine(50, 90, 550, 120));
  lines.push_back(MakeLine(50, 130, 160, 160));
  EXPECT_EQ(NeuralDropFaintLines(pix, &lines), 0);
  EXPECT_EQ(lines.size(), 3u);
  pixDestroy(&pix);
}

// A column which reaches the edge of a closely cut image stays, and so do
// the lines of a page with few long lines.
TEST_F(NeuralLinesTest, DropEdgeLinesKeepsColumns) {
  std::vector<NeuralLine> lines = PageLines(300, 900);
  for (int i = 0; i < 12; ++i) {
    lines.push_back(MakeLine(0, 50 + 40 * i, 280, 80 + 40 * i));
  }
  EXPECT_EQ(NeuralDropEdgeLines(1000, &lines), 0);
  EXPECT_EQ(lines.size(), 24u);
  lines = PageLines(100, 900);
  lines.resize(9);
  for (int i = 0; i < 4; ++i) {
    lines.push_back(MakeLine(0, 50 + 40 * i, 60, 80 + 40 * i));
  }
  EXPECT_EQ(NeuralDropEdgeLines(1000, &lines), 0);
  EXPECT_EQ(lines.size(), 13u);
}

// Returns the next of a row of numbers in [0, 1) which look random.
static float NextRandom(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return (*state >> 8) * (1.0f / 16777216.0f);
}

// A convolution with 8 bit integers gives nearly what the one with float
// gives.
TEST_F(NeuralLinesTest, IntConvolution) {
  for (int stride = 1; stride <= 2; ++stride) {
    uint32_t state = 1;
    NeuralConv conv;
    conv.out_channels = 7;
    conv.in_channels = 5;
    conv.stride = stride;
    conv.weights.resize(7 * 5 * 9);
    for (float &w : conv.weights) {
      w = NextRandom(&state) - 0.5f;
    }
    conv.bias.resize(7);
    for (float &b : conv.bias) {
      b = NextRandom(&state) - 0.5f;
    }
    // The input comes from two layers with different steps.
    const std::vector<float> in_steps = {0.02f, 0.02f, 0.02f, 0.05f, 0.05f};
    NeuralPlanes input(5, 6, 8);
    NeuralBytes bytes;
    bytes.Resize(5, 6, 8);
    for (int c = 0; c < 5; ++c) {
      for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 8; ++x) {
          const int value = static_cast<int>(NextRandom(&state) * 128);
          bytes.Pixel(y, x)[c] = value;
          input.Row(c, y)[x] = value * in_steps[c];
        }
      }
    }
    NeuralPlanes expected;
    conv.Forward({&input}, &expected);
    float largest = 0.0f;
    for (int c = 0; c < 7; ++c) {
      for (int y = 0; y < expected.height(); ++y) {
        for (int x = 0; x < expected.width(); ++x) {
          largest = std::max(largest, expected.Row(c, y)[x]);
        }
      }
    }
    ASSERT_GT(largest, 0.0f);
    const float out_step = largest / 127;
    NeuralIntConv int_conv;
    int_conv.Init(conv, in_steps, out_step);
    NeuralBytes output;
    int_conv.Forward(bytes, &output, nullptr);
    ASSERT_EQ(output.channels(), 7);
    ASSERT_EQ(output.height(), expected.height());
    ASSERT_EQ(output.width(), expected.width());
    // Without a ReLU the result is float.
    conv.relu = false;
    NeuralPlanes expected_values;
    conv.Forward({&input}, &expected_values);
    int_conv.Init(conv, in_steps, 0.0f);
    NeuralPlanes values;
    int_conv.Forward(bytes, nullptr, &values);
    ASSERT_EQ(values.channels(), 7);
    for (int c = 0; c < 7; ++c) {
      for (int y = 0; y < expected.height(); ++y) {
        for (int x = 0; x < expected.width(); ++x) {
          EXPECT_NEAR(output.Pixel(y, x)[c] * out_step, expected.Row(c, y)[x],
                      0.02f * largest);
          EXPECT_NEAR(values.Row(c, y)[x], expected_values.Row(c, y)[x],
                      0.02f * largest);
        }
      }
    }
  }
}

// The size is doubled with integers as with float, and the channels of the
// second input follow.
TEST_F(NeuralLinesTest, UpsampleBytes) {
  uint32_t state = 7;
  NeuralPlanes input(2, 3, 4);
  NeuralBytes bytes;
  bytes.Resize(2, 3, 4);
  for (int c = 0; c < 2; ++c) {
    for (int y = 0; y < 3; ++y) {
      for (int x = 0; x < 4; ++x) {
        const int value = static_cast<int>(NextRandom(&state) * 128);
        bytes.Pixel(y, x)[c] = value;
        input.Row(c, y)[x] = value;
      }
    }
  }
  NeuralBytes skip;
  skip.Resize(1, 6, 8);
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 8; ++x) {
      skip.Pixel(y, x)[0] = y * 8 + x;
    }
  }
  NeuralPlanes expected;
  NeuralUpsample2(input, &expected);
  NeuralBytes output;
  NeuralUpsampleBytes2(bytes, &skip, &output);
  ASSERT_EQ(output.channels(), 3);
  ASSERT_EQ(output.height(), 6);
  ASSERT_EQ(output.width(), 8);
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 8; ++x) {
      for (int c = 0; c < 2; ++c) {
        EXPECT_NEAR(output.Pixel(y, x)[c], expected.Row(c, y)[x], 0.51f);
      }
      EXPECT_EQ(output.Pixel(y, x)[2], y * 8 + x);
    }
  }
}

// The whole network runs with 8 bit integers if it has the scales for them.
TEST_F(NeuralLinesTest, IntNetwork) {
  NeuralLineNet net;
  EXPECT_FALSE(
      net.SetLayers(ConstantLayers(2.0f), 16.0f, std::vector<float>(5, 1.0f)));
  for (float output : {2.0f, -2.0f}) {
    ASSERT_TRUE(net.SetLayers(ConstantLayers(output), 16.0f,
                              std::vector<float>(18, 1.0f)));
    EXPECT_FALSE(net.use_int());
    net.set_use_int(true);
    EXPECT_TRUE(net.use_int());
    std::vector<float> image(32 * 48, 0.5f);
    std::vector<uint8_t> mask;
    net.Forward(image.data(), 32, 48, 0.5f, &mask);
    ASSERT_EQ(mask.size(), 32u * 48u);
    EXPECT_EQ(std::count(mask.begin(), mask.end(), 1),
              output > 0 ? 32 * 48 : 0);
  }
  // Without the scales it stays with float.
  ASSERT_TRUE(net.SetLayers(ConstantLayers(2.0f), 16.0f));
  net.set_use_int(true);
  EXPECT_FALSE(net.use_int());
}

TEST_F(NeuralLinesTest, ReadingOrderOfNothing) {
  std::vector<NeuralLine> lines;
  EXPECT_TRUE(NeuralOrderLines(&lines).empty());
}

// The layers must fit to each other.
// The baseline of a straight line has two points, that of a bent line more.
TEST_F(NeuralLinesTest, Baseline) {
  NeuralLine line;
  // A level line with steps of the mask, 40 high.
  for (int k = 0; k < 20; ++k) {
    line.x.push_back(100.0f + 50.0f * k);
    line.upper.push_back(200.0f + (k % 3 == 0 ? 2.0f : 0.0f));
    line.lower.push_back(240.0f + (k % 3 == 0 ? 2.0f : 0.0f));
  }
  std::vector<std::pair<float, float>> points = NeuralBaseline(line, 10.0f);
  ASSERT_EQ(points.size(), 2u);
  // The outermost points are not used.
  EXPECT_FLOAT_EQ(points[0].first, 150.0f);
  EXPECT_FLOAT_EQ(points[1].first, 1000.0f);
  EXPECT_NEAR(points[0].second, 230.7f, 1.5f);
  EXPECT_NEAR(points[1].second, 230.7f, 1.5f);
  // A sloped line stays straight.
  for (int k = 0; k < 20; ++k) {
    line.upper[k] = 200.0f + 2.0f * k;
    line.lower[k] = 240.0f + 2.0f * k;
  }
  points = NeuralBaseline(line, 10.0f);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_NEAR(points[0].second, 232.0f, 0.01f);
  EXPECT_NEAR(points[1].second, 266.0f, 0.01f);
  // A line with a bend in the middle.
  for (int k = 0; k < 20; ++k) {
    const float drop = k < 10 ? 0.0f : 4.0f * (k - 10);
    line.upper[k] = 200.0f + drop;
    line.lower[k] = 240.0f + drop;
  }
  points = NeuralBaseline(line, 10.0f);
  ASSERT_GE(points.size(), 3u);
  EXPECT_NEAR(points.front().second, 230.0f, 0.5f);
  EXPECT_NEAR(points.back().second, 262.0f, 0.5f);
  for (size_t i = 1; i < points.size(); ++i) {
    EXPECT_GT(points[i].first, points[i - 1].first);
  }
  // Short lines.
  NeuralLine short_line;
  EXPECT_TRUE(NeuralBaseline(short_line, 10.0f).empty());
  short_line.x = {10.0f, 60.0f, 110.0f};
  short_line.upper = {0.0f, 0.0f, 0.0f};
  short_line.lower = {40.0f, 40.0f, 40.0f};
  points = NeuralBaseline(short_line, 10.0f);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_FLOAT_EQ(points[0].first, 10.0f);
  EXPECT_FLOAT_EQ(points[1].second, 30.0f);
}

// Adds a branch for images whose output is the same everywhere.
static void AddImageLayers(float output, std::vector<NeuralConv> *layers) {
  const int *c = kChannels;
  const int shape[4][2] = {{c[2], c[3]}, {c[2], c[2]}, {c[2], c[2]}, {1, c[2]}};
  for (int i = 0; i < 4; ++i) {
    NeuralConv conv;
    conv.out_channels = shape[i][0];
    conv.in_channels = shape[i][1];
    conv.stride = 1;
    conv.kernel = i == 3 ? 1 : 3;
    conv.relu = i != 3;
    conv.weights.assign(static_cast<size_t>(conv.out_channels) *
                            conv.in_channels * conv.kernel * conv.kernel,
                        0.0f);
    conv.bias.assign(conv.out_channels, 0.0f);
    layers->push_back(std::move(conv));
  }
  layers->back().bias[0] = output;
}

// A network with the branch for images finds images. One which says "image"
// everywhere gives one image which is the whole page.
TEST_F(NeuralLinesTest, FindsImages) {
  std::vector<NeuralConv> layers = ConstantLayers(-1.0f);
  AddImageLayers(5.0f, &layers);
  NeuralLineFinder finder;
  ASSERT_TRUE(finder.net().SetLayers(std::move(layers), 16.0f));
  EXPECT_TRUE(finder.net().finds_images());
  // A tall page is worked on in bands, which must fit together.
  for (int height : {617, 9000}) {
    Pix *pix = pixCreate(803, height, 8);
    ASSERT_NE(pix, nullptr);
    std::vector<NeuralLine> lines;
    std::vector<NeuralImage> images(1);
    // A black page is no image, but the cover of a bound volume.
    EXPECT_TRUE(finder.FindLines(pix, &lines, 0.0f, &images));
    EXPECT_TRUE(images.empty());
    pixSetAll(pix);
    EXPECT_TRUE(finder.FindLines(pix, &lines, 0.0f, &images));
    EXPECT_TRUE(lines.empty());
    ASSERT_EQ(images.size(), 1u) << height;
    EXPECT_EQ(images[0].left, 0.0f);
    EXPECT_EQ(images[0].top, 0.0f);
    EXPECT_EQ(images[0].right, 803.0f);
    EXPECT_EQ(images[0].bottom, height);
    // Nobody asks for the images.
    EXPECT_TRUE(finder.FindLines(pix, &lines));
    pixDestroy(&pix);
  }
  // The same network with a branch which never says "image".
  layers = ConstantLayers(1.0f);
  AddImageLayers(-5.0f, &layers);
  ASSERT_TRUE(finder.net().SetLayers(std::move(layers), 16.0f));
  Pix *pix = pixCreate(803, 617, 8);
  std::vector<NeuralLine> lines;
  std::vector<NeuralImage> images(1);
  EXPECT_TRUE(finder.FindLines(pix, &lines, 0.0f, &images));
  EXPECT_EQ(lines.size(), 1u);
  EXPECT_TRUE(images.empty());
  // A network without the branch finds no images.
  ASSERT_TRUE(finder.net().SetLayers(ConstantLayers(1.0f), 16.0f));
  EXPECT_FALSE(finder.net().finds_images());
  images.resize(1);
  EXPECT_TRUE(finder.FindLines(pix, &lines, 0.0f, &images));
  EXPECT_EQ(lines.size(), 1u);
  EXPECT_TRUE(images.empty());
  pixDestroy(&pix);
  // A branch which does not fit the network is not accepted.
  layers = ConstantLayers(1.0f);
  AddImageLayers(5.0f, &layers);
  layers.pop_back();
  EXPECT_FALSE(finder.net().SetLayers(std::move(layers), 16.0f));
  layers = ConstantLayers(1.0f);
  AddImageLayers(5.0f, &layers);
  layers[18].in_channels = kChannels[2];
  layers[18].weights.resize(static_cast<size_t>(layers[18].out_channels) *
                            kChannels[2] * 9);
  EXPECT_FALSE(finder.net().SetLayers(std::move(layers), 16.0f));
}

// Makes the pixels of a rectangle black; right and bottom are outside.
static void DarkRect(Pix *pix, int left, int top, int right, int bottom) {
  for (int y = top; y < bottom; ++y) {
    for (int x = left; x < right; ++x) {
      pixSetPixel(pix, x, y, 0);
    }
  }
}

static void ExpectImage(const NeuralImage &image, float left, float top,
                        float right, float bottom) {
  EXPECT_EQ(image.left, left);
  EXPECT_EQ(image.top, top);
  EXPECT_EQ(image.right, right);
  EXPECT_EQ(image.bottom, bottom);
}

// The box of an image grows until it holds the shapes which are mostly inside
// it, and a dark box at the edge of the page is removed.
TEST_F(NeuralLinesTest, FitsImages) {
  Pix *pix = pixCreate(400, 300, 8);
  ASSERT_NE(pix, nullptr);
  pixSetAll(pix);
  // A drawing with an arm to the right, a letter next to it and a rule below.
  DarkRect(pix, 100, 100, 200, 180);
  DarkRect(pix, 200, 130, 210, 134);
  DarkRect(pix, 212, 120, 214, 140);
  DarkRect(pix, 0, 186, 400, 188);
  // A dark panel, which is much larger than the box on it.
  DarkRect(pix, 260, 10, 390, 70);
  // The cover of the volume in the lower left corner.
  DarkRect(pix, 0, 195, 70, 300);
  // A small drawing at the right edge.
  DarkRect(pix, 350, 230, 380, 260);
  const NeuralImage drawing = {110.0f, 105.0f, 195.0f, 175.0f};
  const NeuralImage panel = {300.0f, 20.0f, 340.0f, 60.0f};
  const NeuralImage cover = {0.0f, 200.0f, 60.0f, 300.0f};
  const NeuralImage at_edge = {340.0f, 220.0f, 400.0f, 280.0f};
  std::vector<NeuralImage> images = {drawing, panel, cover, at_edge};
  NeuralFitImages(pix, 20, &images);
  ASSERT_EQ(images.size(), 3u);
  ExpectImage(images[0], 100.0f, 100.0f, 210.0f, 180.0f);
  ExpectImage(images[1], 300.0f, 20.0f, 340.0f, 60.0f);
  ExpectImage(images[2], 340.0f, 220.0f, 400.0f, 280.0f);
  // A box which may not grow stays as it is.
  images = {drawing};
  NeuralFitImages(pix, 0, &images);
  ASSERT_EQ(images.size(), 1u);
  ExpectImage(images[0], 110.0f, 105.0f, 195.0f, 175.0f);
  // Nothing happens without a grey image.
  images = {cover};
  NeuralFitImages(nullptr, 20, &images);
  EXPECT_EQ(images.size(), 1u);
  Pix *binary = pixCreate(400, 300, 1);
  NeuralFitImages(binary, 20, &images);
  EXPECT_EQ(images.size(), 1u);
  pixDestroy(&binary);
  pixDestroy(&pix);
}

TEST_F(NeuralLinesTest, RejectsWrongLayers) {
  NeuralLineNet net;
  EXPECT_TRUE(net.SetLayers(ConstantLayers(1.0f), 16.0f));
  EXPECT_TRUE(net.loaded());
  std::vector<NeuralConv> layers = ConstantLayers(1.0f);
  layers.pop_back();
  EXPECT_FALSE(net.SetLayers(std::move(layers), 16.0f));
  EXPECT_FALSE(net.loaded());
  layers = ConstantLayers(1.0f);
  layers[10].in_channels = kChannels[3]; // without the channels of the way down
  layers[10].weights.resize(static_cast<size_t>(layers[10].out_channels) *
                            kChannels[3] * 9);
  EXPECT_FALSE(net.SetLayers(std::move(layers), 16.0f));
  layers = ConstantLayers(1.0f);
  layers[3].weights.pop_back();
  EXPECT_FALSE(net.SetLayers(std::move(layers), 16.0f));
  EXPECT_FALSE(net.SetLayers(ConstantLayers(1.0f), 0.0f));
}

TEST_F(NeuralLinesTest, LoadsModelFile) {
  const std::string good = TmpName("good.bin");
  WriteModel(good, ConstantLayers(1.0f));
  NeuralLineNet net;
  EXPECT_TRUE(net.Load(good));
  EXPECT_FLOAT_EQ(net.line_height(), 16.0f);
  // A file which ends too early, a file with other content and no file.
  const std::string cut = TmpName("cut.bin");
  WriteModel(cut, ConstantLayers(1.0f), 500);
  EXPECT_FALSE(net.Load(cut));
  EXPECT_FALSE(net.loaded());
  const std::string other = TmpName("other.bin");
  FILE *fp = fopen(other.c_str(), "wb");
  ASSERT_NE(fp, nullptr);
  fputs("This is not a model of the line detection network.", fp);
  fclose(fp);
  EXPECT_FALSE(net.Load(other));
  EXPECT_FALSE(net.Load(TmpName("missing.bin")));
}

// A model file may have the weights as 8 bit integers with a factor for each
// output of a convolution, with or without the scales for 8 bit integers.
TEST_F(NeuralLinesTest, LoadsByteWeights) {
  // The last convolution gets 1 from each input and adds two weights to a
  // bias of -0.2. In the file the weights are 127 and -100 both times.
  for (float factor : {1.0f, 0.5f}) {
    std::vector<NeuralConv> layers = ConstantLayers(-0.2f);
    std::fill(layers[16].bias.begin(), layers[16].bias.end(), 1.0f);
    layers[17].weights[0] = 1.27f * factor;
    layers[17].weights[1] = -1.0f * factor;
    // 0.07 with the factor 1 and -0.065 with the factor 0.5.
    const int expected = factor == 1.0f ? 32 * 48 : 0;
    const std::vector<float> image(32 * 48, 0.5f);
    std::vector<uint8_t> mask;
    const size_t all = static_cast<size_t>(-1);
    const std::string plain = TmpName("bytes.bin");
    WriteModel(plain, layers, all, 3);
    NeuralLineNet net;
    ASSERT_TRUE(net.Load(plain));
    net.set_use_int(true);
    EXPECT_FALSE(net.use_int());
    net.Forward(image.data(), 32, 48, 0.5f, &mask);
    EXPECT_EQ(std::count(mask.begin(), mask.end(), 1), expected);
    const std::string scaled = TmpName("bytes-scales.bin");
    WriteModel(scaled, layers, all, 3, std::vector<float>(18, 1.0f));
    ASSERT_TRUE(net.Load(scaled));
    net.Forward(image.data(), 32, 48, 0.5f, &mask);
    EXPECT_EQ(std::count(mask.begin(), mask.end(), 1), expected);
    net.set_use_int(true);
    EXPECT_TRUE(net.use_int());
    net.Forward(image.data(), 32, 48, 0.5f, &mask);
    EXPECT_EQ(std::count(mask.begin(), mask.end(), 1), expected);
  }
  // A file which ends in the weights, and one with too few scales.
  const std::string cut = TmpName("bytes-cut.bin");
  WriteModel(cut, ConstantLayers(1.0f), 500, 3);
  NeuralLineNet net;
  EXPECT_FALSE(net.Load(cut));
  EXPECT_FALSE(net.loaded());
  const std::string few = TmpName("bytes-few.bin");
  WriteModel(few, ConstantLayers(1.0f), static_cast<size_t>(-1), 3,
             std::vector<float>(5, 1.0f));
  EXPECT_FALSE(net.Load(few));
}

static NeuralImage MakeImage(float left, float top, float right, float bottom) {
  NeuralImage image;
  image.left = left;
  image.top = top;
  image.right = right;
  image.bottom = bottom;
  return image;
}

// An initial is an image with the first lines of a text beside it.
TEST_F(NeuralLinesTest, FindsInitials) {
  // A page with lines of 40 pixels height: a heading, four lines beside an
  // initial of five line heights, and two lines below it.
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 100, 900, 140));
  lines.push_back(MakeLine(310, 200, 900, 240));
  lines.push_back(MakeLine(310, 250, 900, 290));
  lines.push_back(MakeLine(310, 300, 900, 340));
  lines.push_back(MakeLine(310, 350, 900, 390));
  lines.push_back(MakeLine(100, 410, 900, 450));
  lines.push_back(MakeLine(100, 460, 900, 500));
  std::vector<NeuralImage> images;
  images.push_back(MakeImage(100, 195, 300, 395));
  // A picture with no line beside it.
  images.push_back(MakeImage(400, 600, 600, 800));
  EXPECT_EQ(NeuralFindInitials(lines, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  EXPECT_EQ(images[1].initial_line, -1);
  // An initial in a frame which reaches above its first line.
  images.assign(1, MakeImage(100, 142, 300, 395));
  EXPECT_EQ(NeuralFindInitials(lines, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  // A picture which is too wide, and one which is too high.
  images.assign(1, MakeImage(-250, 195, 300, 395));
  images.push_back(MakeImage(100, 195, 300, 795));
  EXPECT_EQ(NeuralFindInitials(lines, &images), 0);
  EXPECT_EQ(images[0].initial_line, -1);
  EXPECT_EQ(images[1].initial_line, -1);
  // A picture with a caption beside its middle: the first line starts below
  // the top, and the last one ends above the foot.
  images.assign(1, MakeImage(100, 195, 300, 395));
  std::vector<NeuralLine> caption = lines;
  caption.erase(caption.begin() + 4);
  caption.erase(caption.begin() + 1);
  caption[1] = MakeLine(310, 260, 900, 300);
  caption[2] = MakeLine(310, 310, 900, 350);
  EXPECT_EQ(NeuralFindInitials(caption, &images), 0);
  // Text to the left of the picture: it stands in a column of pictures or
  // in the middle of a line.
  std::vector<NeuralLine> column = lines;
  column.push_back(MakeLine(20, 260, 95, 300));
  EXPECT_EQ(NeuralFindInitials(column, &images), 0);
  // A line which crosses the picture.
  std::vector<NeuralLine> crossing = lines;
  crossing.push_back(MakeLine(20, 280, 280, 320));
  EXPECT_EQ(NeuralFindInitials(crossing, &images), 0);
  EXPECT_EQ(images[0].initial_line, -1);
  // A line inside the picture is the letter itself or a scrap.
  std::vector<NeuralLine> inside = lines;
  inside.push_back(MakeLine(120, 280, 280, 320));
  EXPECT_EQ(NeuralFindInitials(inside, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  // A page without lines has no initials.
  EXPECT_EQ(NeuralFindInitials(std::vector<NeuralLine>(), &images), 0);
}

// A plain initial is a large letter in the indent of the first lines of a
// block.
TEST_F(NeuralLinesTest, FindsPlainInitials) {
  // Lines of 40 pixels height: one line, two lines which start 100 pixels
  // further right, and two lines below them.
  std::vector<NeuralLine> lines;
  lines.push_back(MakeLine(100, 150, 900, 190));
  lines.push_back(MakeLine(200, 200, 900, 240));
  lines.push_back(MakeLine(200, 250, 900, 290));
  lines.push_back(MakeLine(100, 300, 900, 340));
  lines.push_back(MakeLine(100, 350, 900, 390));
  Pix *page = pixCreate(1000, 500, 1);
  // The text of the lines.
  for (const NeuralLine &line : lines) {
    pixRasterop(page, static_cast<int>(line.left) + 5,
                static_cast<int>(line.top) + 5,
                static_cast<int>(line.right - line.left) - 10, 30, PIX_SET,
                nullptr, 0, 0);
  }
  // Nothing in the indent: the lines are a quotation.
  std::vector<NeuralImage> images;
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 0);
  // Two numbers of a list in the indent.
  pixRasterop(page, 110, 205, 60, 30, PIX_SET, nullptr, 0, 0);
  pixRasterop(page, 110, 255, 60, 30, PIX_SET, nullptr, 0, 0);
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 0);
  EXPECT_TRUE(images.empty());
  // A letter of 90 x 92 pixels in the indent.
  pixRasterop(page, 105, 200, 90, 92, PIX_SET, nullptr, 0, 0);
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 1);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_EQ(images[0].initial_line, 1);
  EXPECT_FLOAT_EQ(images[0].left, 105.0f);
  EXPECT_FLOAT_EQ(images[0].top, 200.0f);
  EXPECT_FLOAT_EQ(images[0].right, 195.0f);
  EXPECT_FLOAT_EQ(images[0].bottom, 292.0f);
  // It is not added again if it is an image already.
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 0);
  EXPECT_EQ(images.size(), 1u);
  // It is the first letter of a large word if a line holds it.
  images.clear();
  std::vector<NeuralLine> word = lines;
  word.push_back(MakeLine(100, 195, 400, 297));
  word.back().block = 1;
  EXPECT_EQ(NeuralFindPlainInitials(word, page, &images), 0);
  // A part which is joined to the text of the first line is no letter.
  images.clear();
  pixRasterop(page, 195, 210, 10, 20, PIX_SET, nullptr, 0, 0);
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 0);
  pixRasterop(page, 195, 210, 10, 20, PIX_CLR, nullptr, 0, 0);
  // A line beside the letter may start within it.
  std::vector<NeuralLine> steps = lines;
  steps[2] = MakeLine(150, 250, 900, 290);
  EXPECT_EQ(NeuralFindPlainInitials(steps, page, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  // A letter with a slanted side below a heading: three lines, each starts
  // a little further left.
  images.clear();
  std::vector<NeuralLine> slanted = lines;
  slanted[0] = MakeLine(400, 150, 800, 190);
  slanted[1] = MakeLine(215, 200, 900, 240);
  slanted[3] = MakeLine(185, 300, 900, 340);
  slanted.push_back(MakeLine(100, 400, 900, 440));
  EXPECT_EQ(NeuralFindPlainInitials(slanted, page, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  // Without the lines below them the line above them tells where the margin
  // is.
  images.clear();
  lines.resize(3);
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 1);
  EXPECT_EQ(images[0].initial_line, 1);
  // A heading above them does not start further left: no indent.
  images.clear();
  lines[0] = MakeLine(300, 150, 700, 190);
  EXPECT_EQ(NeuralFindPlainInitials(lines, page, &images), 0);
  pixDestroy(&page);
}

// The network runs on images of any size and depth. A network which says
// "line" everywhere gives one line which is the whole page, and a network
// which never says so gives none.
TEST_F(NeuralLinesTest, FindsLines) {
  NeuralLineFinder finder;
  ASSERT_TRUE(finder.net().SetLayers(ConstantLayers(1.0f), 16.0f));
  for (int depth : {1, 8, 32}) {
    Pix *pix = pixCreate(803, 617, depth);
    ASSERT_NE(pix, nullptr);
    std::vector<NeuralLine> lines;
    EXPECT_TRUE(finder.FindLines(pix, &lines));
    ASSERT_EQ(lines.size(), 1u) << depth;
    EXPECT_LE(lines[0].left, 0.0f);
    EXPECT_GE(lines[0].right, 803.0f);
    EXPECT_LE(lines[0].top, 0.0f);
    EXPECT_GE(lines[0].bottom, 617.0f);
    EXPECT_EQ(lines[0].block, 0);
    EXPECT_EQ(lines[0].x.size(), lines[0].upper.size());
    EXPECT_EQ(lines[0].x.size(), lines[0].lower.size());
    pixDestroy(&pix);
  }
  // A tall page is worked on in bands, which must fit together.
  Pix *tall = pixCreate(400, 9000, 8);
  ASSERT_NE(tall, nullptr);
  std::vector<NeuralLine> tall_lines;
  EXPECT_TRUE(finder.FindLines(tall, &tall_lines));
  ASSERT_EQ(tall_lines.size(), 1u);
  EXPECT_LE(tall_lines[0].top, 0.0f);
  EXPECT_GE(tall_lines[0].bottom, 9000.0f);
  EXPECT_NEAR(finder.last_mask_fraction(), 1.0f, 0.01f);
  // No lines are returned if the lines of the first pass cover too little.
  EXPECT_TRUE(finder.FindLines(tall, &tall_lines, 0.5f));
  EXPECT_EQ(tall_lines.size(), 1u);
  EXPECT_TRUE(finder.FindLines(tall, &tall_lines, 1.5f));
  EXPECT_TRUE(tall_lines.empty());
  EXPECT_NEAR(finder.last_mask_fraction(), 1.0f, 0.01f);
  pixDestroy(&tall);
  ASSERT_TRUE(finder.net().SetLayers(ConstantLayers(-1.0f), 16.0f));
  Pix *pix = pixCreate(803, 617, 8);
  std::vector<NeuralLine> lines;
  EXPECT_TRUE(finder.FindLines(pix, &lines));
  EXPECT_TRUE(lines.empty());
  EXPECT_EQ(finder.last_mask_fraction(), 0.0f);
  pixDestroy(&pix);
  // An image which is too small for a line, and no image.
  pix = pixCreate(5, 5, 8);
  EXPECT_TRUE(finder.FindLines(pix, &lines));
  EXPECT_TRUE(lines.empty());
  pixDestroy(&pix);
  EXPECT_FALSE(finder.FindLines(nullptr, &lines));
  NeuralLineFinder no_net;
  pix = pixCreate(803, 617, 8);
  EXPECT_FALSE(no_net.FindLines(pix, &lines));
  pixDestroy(&pix);
}

} // namespace tesseract
