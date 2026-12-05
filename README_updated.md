# Malaria Detection on Edge Devices

> **Embedded machine-learning project using the Edge Impulse SDK and
> TensorFlow Lite Micro (TFLM).**

This repository contains an embedded inference project intended to
classify microscopy/camera images into two classes associated with
malaria detection. It includes an Edge Impulse inference library, a
TensorFlow Lite model, model metadata, and supporting
signal/image-processing code.

> \[!IMPORTANT\] This README describes what can be established from the
> supplied project notes and metadata. The exact neural-network layer
> sequence, training dataset, class-label strings, camera board, and
> runtime output interface were not included in the supplied material.
> Those details are deliberately not guessed. This is an experimental ML
> project, **not a clinically validated diagnostic device**; predictions
> must not be used as a substitute for laboratory testing or
> professional diagnosis.

------------------------------------------------------------------------

## 1. Project purpose

The goal is to run a trained machine-learning model close to the
image-capture device rather than sending every image to a remote server.

The intended application is:

1.  Capture an image of a prepared blood-smear sample using a camera.
2.  Prepare the image in the format expected by the trained model.
3.  Run inference locally using TensorFlow Lite Micro.
4.  obtain scores for the model's two output classes.
5.  Present the predicted class and its score to the host application or
    user interface.

### Why edge inference?

-   **Low latency:** inference can happen on the device without a
    network round trip.
-   **Offline operation:** after the model and firmware are installed,
    inference need not depend on cloud connectivity.
-   **Privacy:** the image can remain on the device.
-   **Resource efficiency:** the model uses INT8 quantization, a
    representation commonly used to reduce memory and computation on
    embedded hardware.

------------------------------------------------------------------------

## 2. System at a glance

The intended runtime path is an image-classification pipeline:

``` mermaid
flowchart TD
    A["Camera / image source"] --> B["Image buffer"]
    B --> C["Image preparation"]
    C --> D["Edge Impulse classifier interface"]
    D --> E["TensorFlow Lite Micro"]
    E --> F["Two class scores"]
    F --> G["Post-processing"]
    G --> H["Predicted label + score"]
    H --> I["Serial / display / application output"]
```

The diagram is a logical view of the application. The exact
board-specific camera driver and final output device depend on the
example or firmware target selected.

### Main software layers

``` mermaid
flowchart TB
    subgraph APP["Application / board layer"]
      CAM["Camera capture"]
      UI["Serial, display or host output"]
    end
    subgraph EI["Edge Impulse inference layer"]
      API["run_classifier / image classifier API"]
      PRE["Image preprocessing and input preparation"]
      POST["Result handling and classification scores"]
    end
    subgraph TFLM["TensorFlow Lite Micro runtime"]
      INTERP["Interpreter"]
      OPS["Registered model operators"]
      MODEL["Quantized model"]
    end
    subgraph SUPPORT["Supporting libraries"]
      DSP["Edge Impulse DSP utilities"]
      CMSIS["CMSIS-DSP (where enabled by target)"]
    end
    CAM --> API
    API --> PRE
    PRE --> INTERP
    INTERP --> OPS
    OPS --> MODEL
    MODEL --> POST
    POST --> UI
    DSP -. "used by DSP-based impulse blocks" .-> PRE
    CMSIS -. "optimized DSP routines where applicable" .-> DSP
```

**Important distinction:** the supplied metadata identifies the model
sensor as `CAMERA` and gives a 96 × 96 image input. The supplied notes
also describe FFT, filtering, decimation, and wavelet routines in the
SDK. Their presence in the SDK does **not** prove that these operations
are applied to every camera image in this particular inference path.
They are general DSP capabilities and are used only if the configured
impulse / processing block calls them.

------------------------------------------------------------------------

## 3. Model configuration

The supplied `model_metadata.h` information indicates the following
configuration:

  ---------------------------------------------------------------------------
  Setting                                Supplied value Meaning
  --------------------- ------------------------------- ---------------------
  Inference engine               `EI_CLASSIFIER_TFLITE` TensorFlow Lite
                                                        inference backend

  Sensor type             `EI_CLASSIFIER_SENSOR_CAMERA` Camera/image input

  Input width                                      `96` Image width in pixels

  Input height                                     `96` Image height in
                                                        pixels

  Input frames                                      `1` Single image/frame
                                                        per inference window

  Input datatype                                 `INT8` Quantized integer
                                                        input representation

  Output datatype                                `INT8` Quantized integer
                                                        output representation

  Output count                                      `2` Two model
                                                        outputs/classes are
                                                        configured

  Label count                                       `2` Two class labels are
                                                        configured

  Threshold                                       `0.6` Classifier threshold
                                                        configured in
                                                        metadata

  Quantization enabled                              `1` Quantized model path
                                                        is enabled

  Slices per model                                  `4` Edge Impulse
  window                                                window/slicing
                                                        metadata; not
                                                        necessarily four
                                                        camera images
  ---------------------------------------------------------------------------

### What does 96 × 96 × 1 mean?

The metadata specifies a width of 96, a height of 96, and one frame. It
does not, by itself, establish the colour-channel layout. Do not assume
that the model is grayscale solely from `INPUT_FRAMES = 1`; inspect the
generated model input tensor or Edge Impulse image configuration to
determine the actual channel count and layout.

### What does INT8 quantization mean?

A floating-point value is represented by a compact integer using a scale
and zero-point:

\[ x\_{`\mathrm{real}`{=tex}} = (x\_{`\mathrm{int8}`{=tex}} - z),s \]

where:

-   (x\_{`\mathrm{int8}`{=tex}}) is the stored integer,
-   \(z\) is the quantization zero-point,
-   \(s\) is the quantization scale.

The runtime must use the model's actual scale and zero-point. A
hand-written conversion should not be substituted for the generated Edge
Impulse/TFLM input path unless it matches the model metadata exactly.

### What does the 0.6 threshold mean?

The metadata lists `EI_CLASSIFIER_THRESHOLD = 0.6`. The exact way this
threshold is applied depends on the generated classifier and
post-processing code. It should not be interpreted as a medically
meaningful probability or diagnostic certainty. Confirm the class labels
and threshold logic in the generated inference code before describing a
particular output as "infected" or "uninfected".

------------------------------------------------------------------------

## 4. End-to-end processing

### Step 1 --- Acquire an image

The camera or another supported image source supplies image data to the
application. At this stage the data may be in a camera-specific pixel
format and resolution.

Responsibilities of the board/application code typically include:

-   initializing the camera;
-   capturing a frame;
-   ensuring the buffer remains valid while inference runs;
-   passing the image through the interface expected by the generated
    classifier.

The exact capture API is platform-specific. The repository notes mention
example targets such as ESP32, Arduino Nano 33 BLE Sense, and Nicla
Vision, but do not establish which one is the project's active target.

### Step 2 --- Prepare the image

The model expects a 96 × 96 input according to the supplied metadata.
The image-preparation path may need to perform operations such as:

1.  **Resize/crop:** adapt the captured frame to the model's required
    dimensions and aspect ratio.
2.  **Pixel-layout conversion:** arrange channels and pixels in the
    expected order.
3.  **Scaling/normalization:** apply the preprocessing convention used
    during model training.
4.  **Quantization:** convert values to the model's expected integer
    representation using its quantization parameters.

The supplied notes show Edge Impulse image preprocessing examples for
scaling and optional mean subtraction. Which branch runs is controlled
by the generated model configuration; it is not safe to assume all
scaling modes run for this project.

### Step 3 --- Invoke the classifier

The application calls the generated Edge Impulse classifier interface
(for example, `run_classifier` or the image-specific entry point
available in the generated library).

Conceptually:

``` cpp
// Illustrative pseudocode only.
// Use the exact signal/image structure and API from the generated project.
ei_impulse_result_t result = {};

EI_IMPULSE_ERROR status = run_classifier(&signal, &result, false);

if (status != EI_IMPULSE_OK) {
    // Handle inference error.
}
```

The generated Edge Impulse code prepares the input and dispatches
inference through the configured inference engine.

### Step 4 --- Run TensorFlow Lite Micro inference

The TFLM runtime performs the embedded model execution. At a high level:

``` mermaid
flowchart TD
    A["Prepared model input"] --> B["TFLM input tensor"]
    B --> C["Interpreter Invoke()"]
    C --> D["Model operators execute"]
    D --> E["Output tensor"]
    E --> F["Edge Impulse result structure"]
```

The model file contains learned parameters and the computation graph.
TFLM supplies the interpreter and embedded operator implementations
needed to execute that graph.

The exact CNN architecture (number of convolution layers, kernel sizes,
pooling layers, activation functions, and dense layers) cannot be
derived from `model_metadata.h`. Inspect the `.tflite` model or its
training/export report before documenting those details.

### Step 5 --- Interpret the result

The classifier returns scores associated with the configured labels. The
application can iterate through the classification entries and print
their labels and values:

``` cpp
for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    ei_printf("%s: ", result.classification[i].label);
    ei_printf_float(result.classification[i].value);
    ei_printf("\\n");
}
```

Use the actual labels returned by the generated model. Do not hard-code
"infected" and "uninfected" unless the label map confirms that ordering.

### Step 6 --- Present the result

The application layer decides what to do with the result, for example:

-   print the label and score over serial;
-   show a result on a display;
-   send the result to a connected host;
-   trigger an application-level status indicator.

The supplied notes do not identify which of these outputs is implemented
in the current firmware.

------------------------------------------------------------------------

## 5. DSP and signal-processing code in the SDK

The supplied project notes identify DSP functionality under the Edge
Impulse SDK, particularly `dsp/spectral/feature.hpp`, signal utilities,
wavelet utilities, and CMSIS-DSP support.

These functions are useful when an impulse is configured to process
sampled signals or derived features. They should be treated as
**available SDK functionality**, not automatically as stages in the
camera-image classifier.

### Spectral feature extraction

The notes identify functions including:

-   `extract_spec_features`
-   `extract_spectral_analysis_features_v4`
-   `get_start_stop_bin`

The described feature calculations include:

  -----------------------------------------------------------------------
  Feature / operation                 Purpose
  ----------------------------------- -----------------------------------
  FFT                                 Converts a sampled signal from time
                                      domain to frequency domain

  RMS                                 Describes signal magnitude/energy

  Skewness                            Describes distribution asymmetry

  Kurtosis                            Describes distribution
                                      tail/peakedness

  Spectral power edge                 Describes where a selected
                                      proportion of spectral power is
                                      reached

  Log scaling                         Compresses a feature's dynamic
                                      range
  -----------------------------------------------------------------------

### Filtering and decimation

The notes also identify signal-processing utilities such as
`signal::sosfilt`, `signal::get_decimated_size`, and
`signal::decimate_simple`.

-   **Filtering** suppresses unwanted frequency components.
-   **Decimation** reduces the number of samples. Proper anti-alias
    filtering is required before downsampling.
-   **Mean removal** subtracts the signal average to centre it around
    zero.

These operations apply to sampled signals when configured. They are not
equivalent to resizing or normalizing an image.

### Wavelet analysis

Wavelet transforms represent signal behaviour at multiple time/frequency
scales. They can be useful for non-stationary signals whose frequency
content changes over time. The notes mention wavelet feature extraction,
but do not establish that wavelet features feed the current camera
model.

### CMSIS-DSP

CMSIS-DSP provides optimized signal-processing routines for supported
Arm Cortex-M targets. Whether a particular routine is used depends on
the build target and compile-time configuration.

------------------------------------------------------------------------

## 6. Important source files and responsibilities

The supplied notes identify the following files/directories. Exact paths
can vary slightly with the generated Edge Impulse export.

  -----------------------------------------------------------------------
  File / directory                    Responsibility
  ----------------------------------- -----------------------------------
  `kumar07-project-1_inferencing.h`   Main generated Edge Impulse
                                      inference header / public interface

  `model-parameters/`                 Generated model configuration and
                                      parameter metadata

  `tflite-model/`                     TensorFlow Lite model
                                      representation and related
                                      generated files

  `edge-impulse-sdk/`                 Edge Impulse runtime, classifier,
                                      image/DSP utilities and supporting
                                      code

  `ei_run_classifier.h`               Classifier orchestration,
                                      preprocessing and result handling

  `tflite_micro.h`                    TensorFlow Lite Micro integration /
                                      interpreter support

  `model_metadata.h`                  Model dimensions, sensor type,
                                      datatypes, labels/counts and other
                                      configuration

  `image.hpp`                         Image-processing helpers such as
                                      resizing/cropping where used

  `ei_run_dsp.h`                      DSP feature-processing integration

  `dsp/spectral/feature.hpp`          Spectral feature extraction
                                      routines

  `dsp/wavelet/`                      Wavelet-related utilities

  CMSIS-DSP components                Optimized DSP operations for
                                      supported Arm targets
  -----------------------------------------------------------------------

Some of these are SDK or generated-library files rather than code
written specifically for this project. When debugging, identify whether
a behaviour comes from the application, generated Edge Impulse code,
TFLM, or a support library.

------------------------------------------------------------------------

## 7. Repository layout

A simplified view based on the supplied notes:

``` text
maleria-detection-ml-project/
├── examples/
│   ├── ... platform-specific example projects
│   └── ... board integration examples
└── kumar07-project-1_inferencing/
    └── src/
        ├── kumar07-project-1_inferencing.h
        ├── model-parameters/
        ├── tflite-model/
        └── edge-impulse-sdk/
            ├── classifier/
            ├── dsp/
            │   ├── spectral/
            │   └── wavelet/
            └── ... other SDK components
```

This is an illustrative structure, not a complete directory listing. Use
`tree -L 4` (Linux/macOS) or inspect the repository in your IDE to
confirm the exact current layout.

------------------------------------------------------------------------

## 8. Build and run

The supplied notes do not specify the exact board, build system, camera
driver, or selected example. Therefore, the correct build commands
depend on the target platform.

A practical setup sequence is:

1.  Extract the project archive, if working from the ZIP:

    ``` bash
    unzip marchproject.zip
    ```

2.  Open the example directory corresponding to the board you actually
    use.

3.  Install that example's required board core, libraries, and
    toolchain.

4.  Confirm that the generated inference library is included in the
    build.

5.  Configure the camera and ensure the captured image format matches
    the generated image input path.

6.  Build and flash the firmware using the instructions for that
    specific example.

7.  Open the serial monitor or configured output interface and test with
    sample images.

Do not assume that every example directory is a complete application for
the same board. Select one target and follow its platform-specific setup
instructions.

------------------------------------------------------------------------

## 9. Troubleshooting checklist

  -----------------------------------------------------------------------
  Symptom                             What to check
  ----------------------------------- -----------------------------------
  Build cannot find an inference      Confirm the generated library path
  header                              and include directories

  Camera initialization fails         Check board selection, camera
                                      wiring, driver and supported sensor

  Input dimensions mismatch           Confirm resize/crop path and model
                                      input dimensions

  Incorrect or unstable predictions   Check image quality, lighting,
                                      focus, preprocessing and
                                      training/inference consistency

  TFLM allocation or memory error     Check tensor arena size, model
                                      operators and target RAM

  Output labels appear reversed       Read the actual generated label
                                      map; do not assume class index
                                      order

  Scores do not behave like           Check output dequantization and
  probabilities                       classifier post-processing

  DSP code appears unused             Confirm whether the selected
                                      impulse contains a DSP processing
                                      block
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 10. Limitations and items to verify

The following details are not established by the supplied README notes
and should be verified from the actual source/model before being stated
as facts:

-   exact training dataset, number of images, and train/validation/test
    split;
-   exact class label strings and their index order;
-   exact CNN/model layer architecture and parameter count;
-   colour-channel count and pixel layout of the model input;
-   exact resize, crop, normalization, and quantization path;
-   whether FFT, wavelet, filtering, or decimation is used by the active
    image-classification impulse;
-   exact hardware board and camera module used by the application;
-   exact display/serial/network output implementation;
-   measured accuracy, sensitivity, specificity, latency, RAM and flash
    usage.

A model metadata header describes configuration; it is not a substitute
for the model graph, training report, or experimental evaluation.

------------------------------------------------------------------------

## 11. Suggested validation and evaluation

For a meaningful ML evaluation, report metrics on a held-out test set
that was not used for training or model selection. For a two-class
medical-image task, useful measures include:

-   confusion matrix;
-   sensitivity/recall for the positive class;
-   specificity;
-   precision;
-   F1-score;
-   ROC-AUC, where appropriate;
-   inference latency and peak memory on the target device.

Also document sample preparation, image acquisition conditions, and the
source of the dataset. Avoid reporting a single accuracy value without
the dataset size, split method, and class balance.

------------------------------------------------------------------------

## 12. Glossary

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Edge Impulse                        Platform/tooling for building and
                                      deploying embedded ML models

  Inference                           Running a trained model on new
                                      input data

  TFLite                              TensorFlow Lite model/runtime
                                      format for efficient inference

  TFLM                                TensorFlow Lite Micro runtime for
                                      microcontrollers

  INT8 quantization                   Representing model values with
                                      8-bit integers using scale and
                                      zero-point

  Preprocessing                       Preparing raw input in the
                                      representation expected by the
                                      model

  Feature extraction                  Transforming input into informative
                                      numerical representations

  FFT                                 Fast Fourier Transform; converts
                                      sampled data to frequency-domain
                                      representation

  Wavelet transform                   Multi-scale signal analysis method

  Decimation                          Downsampling a signal, normally
                                      after anti-alias filtering

  Tensor arena                        Memory region used by TFLM for
                                      tensors and intermediate
                                      computation
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 13. References within this repository

For implementation details, start with:

1.  `model_metadata.h` --- confirm the generated model configuration.
2.  `kumar07-project-1_inferencing.h` --- inspect the public inference
    API.
3.  `ei_run_classifier.h` --- follow preprocessing, inference dispatch
    and result handling.
4.  `tflite-model/` --- inspect the actual model graph and tensor
    details.
5.  `examples/` --- identify the board-specific camera and application
    code.
6.  `dsp/` --- inspect DSP operations only if the active impulse uses
    them.

------------------------------------------------------------------------

## Disclaimer

This project is an educational/engineering implementation of embedded
image classification. It is not, on the evidence available here, a
clinically validated malaria screening or diagnostic system. A model
prediction alone cannot confirm or rule out malaria. Clinical use
requires appropriate validation, quality controls, and qualified medical
interpretation.
