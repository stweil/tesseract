///////////////////////////////////////////////////////////////////////
// File:        neurallines.h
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

#ifndef TESSERACT_TEXTORD_NEURALLINES_H_
#define TESSERACT_TEXTORD_NEURALLINES_H_

#include "tesstypes.h" // for TFloat

#include <tesseract/export.h>

#include <cstdint>
#include <string>
#include <utility> // for std::pair
#include <vector>

struct Pix;

namespace tesseract {

struct IntSimdMatrix;

// A grid of float values with several channels and a border of one zero
// pixel on all sides, which is the padding of the 3x3 convolutions.
class TESS_API NeuralPlanes {
public:
  NeuralPlanes() = default;
  NeuralPlanes(int channels, int height, int width) {
    Resize(channels, height, width);
  }
  // Sets the size and fills everything with zero.
  void Resize(int channels, int height, int width);
  int channels() const {
    return channels_;
  }
  int height() const {
    return height_;
  }
  int width() const {
    return width_;
  }
  // Pointer to the pixel (y, 0) of a channel. y may be -1 to height.
  float *Row(int channel, int y) {
    return &data_[(static_cast<size_t>(channel) * (height_ + 2) + y + 1) *
                      stride_ +
                  1];
  }
  const float *Row(int channel, int y) const {
    return &data_[(static_cast<size_t>(channel) * (height_ + 2) + y + 1) *
                      stride_ +
                  1];
  }

private:
  int channels_ = 0;
  int height_ = 0;
  int width_ = 0;
  size_t stride_ = 0;
  std::vector<float> data_;
};

// A convolution with a kernel of 3x3 or 1x1, a bias, an optional step of 2
// and an optional ReLU. Batch normalization is folded into weights and bias.
struct TESS_API NeuralConv {
  int out_channels = 0;
  int in_channels = 0;
  int kernel = 3;
  int stride = 1;
  bool relu = true;
  // [out][in][ky][kx]
  std::vector<float> weights;
  std::vector<float> bias;

  // Runs the convolution on the channels of all inputs, one after the other
  // (a concatenation without a copy). All inputs must have the same size.
  void Forward(const std::vector<const NeuralPlanes *> &inputs,
               NeuralPlanes *output) const;
};

// Doubles the size with bilinear interpolation, as align_corners=False of
// PyTorch does it.
TESS_API void NeuralUpsample2(const NeuralPlanes &input, NeuralPlanes *output);

// A grid of 8 bit integers with several channels and a border of one zero
// pixel on all sides. The channels of a pixel lie side by side.
class TESS_API NeuralBytes {
public:
  // Sets the size and fills everything with zero.
  void Resize(int channels, int height, int width);
  int channels() const {
    return channels_;
  }
  int height() const {
    return height_;
  }
  int width() const {
    return width_;
  }
  // Pointer to the channels of the pixel (y, x). y may be -1 to height and
  // x may be -1 to width.
  int8_t *Pixel(int y, int x) {
    return &data_[(static_cast<size_t>(y + 1) * stride_ + (x + 1)) * channels_];
  }
  const int8_t *Pixel(int y, int x) const {
    return &data_[(static_cast<size_t>(y + 1) * stride_ + (x + 1)) * channels_];
  }

private:
  int channels_ = 0;
  int height_ = 0;
  int width_ = 0;
  size_t stride_ = 0;
  std::vector<int8_t> data_;
};

// A NeuralConv which computes with 8 bit integers: the weights, and the
// values of the input and of the output, which are 0 to 127.
class TESS_API NeuralIntConv {
public:
  // Takes the weights of conv. A step of the integers of input channel i
  // stands for in_steps[i], a step of the output for out_step. Without a
  // ReLU the output is float, and out_step is not used.
  void Init(const NeuralConv &conv, const std::vector<float> &in_steps,
            float out_step);
  // Runs the convolution. The result goes to bytes if a ReLU follows, else
  // to planes. The other one may be nullptr.
  void Forward(const NeuralBytes &input, NeuralBytes *bytes,
               NeuralPlanes *planes) const;

private:
  int out_channels_ = 0;
  int in_channels_ = 0;
  int kernel_ = 3;
  int stride_ = 1;
  bool relu_ = true;
  // A row for each output: [ky][kx][in], and a zero where the functions for
  // the dot products expect a bias.
  std::vector<int8_t> weights_;
  // The same in the order which the functions of simd_ need.
  std::vector<int8_t> shaped_weights_;
  // Factor which makes steps of the output from the sum of an output.
  std::vector<TFloat> scales_;
  // In steps of the output.
  std::vector<float> bias_;
  const IntSimdMatrix *simd_ = nullptr;
};

// Makes integers of the values: value / step, at most 127.
TESS_API void NeuralQuantize(const NeuralPlanes &input, float step,
                             NeuralBytes *output);

// Doubles the size as NeuralUpsample2 does. If skip is not nullptr, it must
// have the size of the output, and its channels follow the enlarged ones in
// each pixel of the output.
TESS_API void NeuralUpsampleBytes2(const NeuralBytes &input,
                                   const NeuralBytes *skip,
                                   NeuralBytes *output);

// The network: a small U-Net. A grey image goes in, and for each pixel a
// value comes out, which is positive on the shrunk core of a text line. A
// network may have a branch for images, which starts at the smallest stage
// and gives a value for each square of kNeuralImageCell pixels.
const int kNeuralImageCell = 16;

class TESS_API NeuralLineNet {
public:
  // Loads the weights. Returns false and reports the reason on failure.
  bool Load(const std::string &filename);
  // Uses the given layers (for tests). Returns false if they do not fit.
  // full_scales is empty or has for each layer the value which the largest
  // 8 bit integer stands for in its output (not used without a ReLU).
  bool SetLayers(std::vector<NeuralConv> &&layers, float line_height,
                 const std::vector<float> &full_scales = {});
  // Computes with 8 bit integers from now on, if use_int is true and the
  // model has the scales for that.
  void set_use_int(bool use_int) {
    use_int_ = use_int && !int_layers_.empty();
  }
  bool use_int() const {
    return use_int_;
  }
  bool loaded() const {
    return !layers_.empty();
  }
  // Height in pixels that a text line must have in the input.
  float line_height() const {
    return line_height_;
  }
  // True if the network has the branch for images.
  bool finds_images() const;
  // Runs the network on an image of height x width values in 0..1. The
  // result has the same size: 1 where a line core is, else 0. image_mask may
  // be nullptr. Otherwise it gets 1 where an image is, with one value for
  // each square of kNeuralImageCell pixels (sizes rounded up), or it is
  // empty if the network has no branch for images.
  void Forward(const float *image, int height, int width, float threshold,
               std::vector<uint8_t> *mask,
               std::vector<uint8_t> *image_mask = nullptr) const;

private:
  bool CheckLayers() const;
  // Makes int_layers_. Returns false if full_scales does not fit.
  bool MakeIntLayers(const std::vector<float> &full_scales);
  // The rest of ForwardBand with 8 bit integers. first is the output of the
  // first convolution.
  void ForwardBandInt(const NeuralPlanes &first, int height, int width,
                      float threshold, uint8_t *mask,
                      uint8_t *image_mask) const;
  // Runs the network on a band of rows and writes height x width mask values,
  // and those for the images unless image_mask is nullptr.
  void ForwardBand(const float *image, int height, int width, float threshold,
                   uint8_t *mask, uint8_t *image_mask) const;
  // Order: e1 (2), e2 (2), e3 (3), e4 (3), d3 (2), d2 (2), d1 (2), head (2),
  // and for images (4), which follow e4.
  std::vector<NeuralConv> layers_;
  // The same layers for 8 bit integers, without the first one, or empty.
  std::vector<NeuralIntConv> int_layers_;
  // Value of a step of the integers which the first convolution gives.
  float first_step_ = 0.0f;
  bool use_int_ = false;
  float line_height_ = 16.0f;
};

// A detected text line in image coordinates (y grows downwards).
struct NeuralLine {
  // Points of the upper and of the lower edge, both from left to right and
  // at the same x positions.
  std::vector<float> x;
  std::vector<float> upper;
  std::vector<float> lower;
  // Bounding box.
  float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;
  // Number of the block of the line.
  int block = -1;
};

// An image which the network found: its bounding box.
struct NeuralImage {
  float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;
  // If the image is an initial, the index of the first of the text lines
  // beside it, else -1. Set by NeuralFindInitials.
  int initial_line = -1;
};

// A part of the mask which is connected by edges of pixels.
struct NeuralComponent {
  int left = 0, top = 0, right = 0, bottom = 0; // right and bottom are outside
  int area = 0;
  // First and last row (outside) of the component in each of its columns.
  std::vector<int> col_top;
  std::vector<int> col_bottom;
};

// Finds the connected components of a mask of height x width.
TESS_API void NeuralFindComponents(const std::vector<uint8_t> &mask, int height,
                                   int width,
                                   std::vector<NeuralComponent> *components);

// Returns the scale for the second pass over a page of the given width. The
// first pass looked at the page scaled by first_scale and found components.
// With the result the core of a line is core pixels thick. The thickness of
// the cores is the median over the components, unless half of their length
// belongs to components which are more than twice as thick: then the page has
// many scraps, as the hatching of a picture gives them, and the long
// components count. A first pass which found less than a line as long as the
// page is wide tells little about the size of the text, so the result is not
// larger than first_scale then.
TESS_API float NeuralSecondScale(const std::vector<NeuralComponent> &components,
                                 int width, float first_scale, float core);

// Puts lines into blocks and into reading order: sets the block of each line
// and returns the indices of the lines in reading order. A block is a column
// of lines which follow each other closely, with the short pieces beside its
// lines. A line over several columns ends the blocks above it and is a block
// of its own, but a single row of pieces between two wide lines is a row of
// their block. The lines may be slanted: what follows what and what shares a
// row is found with the slope of the text, not with the boxes of the lines.
// With the page as an image of 8 bits per pixel, a horizontal rule between
// two lines ends a block.
TESS_API std::vector<int> NeuralOrderLines(std::vector<NeuralLine> *lines,
                                           Pix *grey = nullptr);

// Returns the baseline of a line as points from left to right. The baseline
// lies drop pixels above the lower edge. It is smoothed, and points which are
// not needed to follow it are left out, so that a straight line gets two
// points.
TESS_API std::vector<std::pair<float, float>> NeuralBaseline(
    const NeuralLine &line, float drop);

// Finds the text lines of a page with the network.
// Fits the boxes of images to the grey image of a page. A box grows by at most
// max_growth pixels on each side, until it holds the whole of the dark shapes
// which lie mostly inside it. A box at the edge of the page which is mostly
// dark is no image, but the cover of a bound volume or the frame of a film,
// and is removed.
TESS_API void NeuralFitImages(Pix *grey, int max_growth,
                              std::vector<NeuralImage> *images);

// Joins lines which lie side by side and have no gap between their text. The
// network cuts a line in two where something crosses it, mostly the stroke of
// a pencil. Two lines stay apart if a vertical rule runs between them, or if
// a row near them is apart at the same place, as the columns of a table are.
// Returns the number of lines which were joined to their left neighbour.
TESS_API int NeuralJoinLines(Pix *grey, std::vector<NeuralLine> *lines);

// Removes the lines which show through from the other side of the leaf: the
// network finds them as lines, but they are much fainter than the text of
// the page. The contrast of a line is the difference between the grey levels
// of its paper and of its darkest pixels. A line is removed if it has less
// than 0.4 of the contrast of the text of the page, of which half of the
// length of all lines has less. Text in pale ink or in pencil and a stamp
// mostly have more and stay, and so does all the text of a page where most
// of it is faint. Returns the number of lines which were removed.
TESS_API int NeuralDropFaintLines(Pix *grey, std::vector<NeuralLine> *lines);

// Removes the lines which are scraps of a picture and not text: the network
// finds short lines in the hatching of a woodcut and in a halftone. A line is
// removed if more than half of it lies inside an image, and if it is shorter
// than three times line_height, the height of a text line of the page, and
// than a tenth of the width of the image. So a title inside a border, the
// text of a banner and a short line of a small advertisement stay. Such a
// short line also stays if a wider line which is not removed and about as
// high lies directly above or below it and shares half of its width: it is
// the last word of a text then. Returns the number of lines which were
// removed.
TESS_API int NeuralDropPictureLines(const std::vector<NeuralImage> &images,
                                    float line_height,
                                    std::vector<NeuralLine> *lines);

// Finds the images which are initials: the large first letter of a text,
// often a woodcut, which the network takes for a picture, with the first
// lines of the text beside it. An image is an initial if it is 1.5 to 12 text
// lines high and about as wide as high, if no line crosses it and no text
// lies directly to its left, and if lines start at its right edge, the first
// of them at its top. For an initial in a frame the first line may start in the
// upper half instead, if the last of the lines beside it ends at its foot.
// Sets initial_line of each image to the index of the first line beside it,
// or to -1. Returns the number of initials.
TESS_API int NeuralFindInitials(const std::vector<NeuralLine> &lines,
                                std::vector<NeuralImage> *images);

// Finds the initials which the network does not mark as an image: plain
// large letters two or three lines high. Such a letter stands in the indent
// of the first lines of a block: two to twelve lines which start at about
// the same place, with the next line of the block starting at least a line
// height further left below them. If those lines end their block, the nearest
// text above them which starts further left tells where the margin is. The
// letter is one connected part of the binary image which is at least 1.6 line
// heights high, starts in the indent beside the first of those lines and ends
// before the text and above the next line, and which is no letter of a large
// word that is a line of its own.
// Appends an image with initial_line for each such letter which is not an
// image yet. The lines are in reading order with their blocks set. Returns
// the number of initials which were added.
TESS_API int NeuralFindPlainInitials(const std::vector<NeuralLine> &lines,
                                     Pix *binary,
                                     std::vector<NeuralImage> *images);

// Removes the lines which lie beside the page itself, at the left or right
// edge of an image of the given width: the lines of a strip of the
// neighbouring page, which the scan of a bound volume shows beyond the fold,
// and lines which the edge of the image cuts. The page itself goes from the
// left ends to the right ends of its long lines. Nothing is removed on a
// side where it starts far from the edge, or from a page with few long lines.
// Returns the number of lines which were removed.
TESS_API int NeuralDropEdgeLines(int width, std::vector<NeuralLine> *lines);

class TESS_API NeuralLineFinder {
public:
  // Loads the network. Returns false on failure.
  bool Init(const std::string &filename) {
    return net_.Load(filename);
  }
  NeuralLineNet &net() {
    return net_;
  }
  // FindLines leaves out the lines which NeuralDropEdgeLines removes.
  void set_drop_edge_lines(bool drop) {
    drop_edge_lines_ = drop;
  }
  // Finds the lines of the image, which may have any depth, and returns them
  // in reading order with their blocks. The lines which NeuralDropFaintLines
  // removes are left out. Returns false if the image cannot be
  // used. If the lines of the first pass cover less than min_mask_fraction
  // of the image, which is so for a page that lies on its side, no lines are
  // returned. images may be nullptr. Otherwise it gets the images of the
  // page, if the network has a branch for them, with boxes which
  // NeuralFitImages has fitted, and the lines which NeuralDropPictureLines
  // removes are left out.
  bool FindLines(Pix *pix, std::vector<NeuralLine> *lines,
                 float min_mask_fraction = 0.0f,
                 std::vector<NeuralImage> *images = nullptr) const;
  // Part of the image which the cores of the lines covered in the first pass
  // of the last call of FindLines.
  float last_mask_fraction() const {
    return last_mask_fraction_;
  }
  // Scale of the second pass of the last call of FindLines.
  float last_scale() const {
    return last_scale_;
  }
  // Number of lines which the last call of FindLines joined to another one.
  int last_joined() const {
    return last_joined_;
  }
  // Number of lines which the last call of FindLines left out at the edges.
  int last_dropped() const {
    return last_dropped_;
  }

private:
  // Runs the network on the image scaled by scale and returns the components
  // of the lines, and those of the images, in squares of kNeuralImageCell
  // pixels, unless image_components is nullptr.
  bool Components(Pix *grey, float scale,
                  std::vector<NeuralComponent> *components,
                  std::vector<NeuralComponent> *image_components) const;
  NeuralLineNet net_;
  mutable float last_scale_ = 0.0f;
  mutable int last_joined_ = 0;
  mutable int last_dropped_ = 0;
  bool drop_edge_lines_ = false;
  mutable float last_mask_fraction_ = 0.0f;
};

} // namespace tesseract

#endif // TESSERACT_TEXTORD_NEURALLINES_H_
