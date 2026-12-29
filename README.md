# BMW – Wearable Process Intelligence (WPI)

## 1. Project Overview

The BMW Wearable Process Intelligence project is a proof-of-concept system designed to investigate how artificial intelligence can recognise tools, worker actions and diagnostic decisions within an industrial workshop environment.

The system combines computer vision, speech recognition and process mining to automatically generate structured workflow records from recorded video and audio.

The project also investigates how workers can maintain control over automatically generated records by reviewing, editing, approving or rejecting detected events.

## 2. Project Objectives

- Recognise tools used during workshop activities.
- Identify meaningful worker actions.
- Transcribe spoken information from recorded audio.
- Identify potential diagnostic decisions.
- Generate timestamped and structured event logs.
- Reconstruct workshop processes using process mining.
- Develop a worker review and approval interface.
- Evaluate baseline and improved model performance.
- Investigate privacy, security, ethics and industrial feasibility.

## 3. Development Team

| Team Member | Primary Responsibility |
|---|---|
| Mathew | Computer vision, tool recognition, action recognition and process mining |
| Emmanuel | Speech recognition, audio processing and diagnostic decision detection |
| Both | System integration, testing, documentation, worker interface and evaluation |

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| OpenCV 4.11.0 | Video capture and image processing |
| TensorFlow 2.15.1 | AI model loading and inference |
| NumPy 1.26.4 | Numerical and image array processing |
| Pillow | Image preprocessing |
| Google Teachable Machine | Initial tool classification model |
| Whisper / Vosk | Proposed speech recognition |
| SQLite | Proposed structured event storage |
| PM4Py | Proposed process mining |
| Gradio | Proposed worker review interface |
| GitHub | Version control and collaboration |
| VS Code | Development environment |

## 5. System Architecture

The proposed system follows the pipeline below:

```text
Recorded Video and Audio
          |
          +-------------------------+
          |                         |
   Computer Vision          Speech Recognition
          |                         |
   Tool Recognition           Transcription
   Action Recognition         Decision Detection
          |                         |
          +------------+------------+
                       |
                Event Processing
                       |
               Structured Event Log
                       |
                 SQLite Database
                       |
                  Process Mining
                       |
              Worker Review Interface
                       |
                Approved Workflow
```

The computer vision component is currently under development. The remaining components represent the proposed architecture and have not yet been fully integrated.

## 6. Project Structure

```text
BMW-WPI/
|
|-- src/
|   |-- __init__.py
|   |
|   |-- computer_vision/
|   |   |-- __init__.py
|   |   |-- video_capture.py
|   |   |-- dataset_builder.py
|   |   |-- tool_classifier.py
|   |
|   |-- speech_recognition/
|   |-- event_processing/
|   |-- process_mining/
|   |-- interface/
|
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- annotations/
|   |-- training/
|   |   |-- spanner/
|   |   |-- screwdriver/
|   |   |-- pliers/
|   |   |-- background/
|   |-- testing/
|
|-- models/
|   |-- baseline/
|       |-- keras_model.h5
|       |-- labels.txt
|
|-- docs/
|   |-- research/
|   |-- architecture/
|   |-- evaluation/
|
|-- config/
|-- scripts/
|-- tests/
|-- .venv/
|-- .gitignore
|-- requirements.txt
|-- README.md
```

The data, model and virtual environment directories are stored locally and excluded from GitHub.

## 7. Directory Responsibilities

| Directory | Responsibility |
|---|---|
| computer_vision | Video processing, tool recognition and action recognition |
| speech_recognition | Audio processing, transcription and speech analysis |
| event_processing | Combining and organising detected events |
| process_mining | Reconstructing workshop workflows |
| interface | Worker review and approval interface |
| data | Training, testing and recorded datasets |
| models | Exported and trained AI models |
| docs | Research, architecture and evaluation documentation |
| config | Application configuration |
| scripts | Supporting development scripts |
| tests | Automated and functional testing |

## 8. Current Implementation

### 8.1 Video Capture

File: `src/computer_vision/video_capture.py`

Implemented functionality:

- Webcam input.
- Recorded video input.
- Video source validation.
- Frame extraction.
- Frame rate detection.
- Video resolution detection.
- Total frame count.
- Video duration calculation.
- Frame timestamp calculation.
- Frame sampling.
- Video playback.

The initial frame sampling target is five frames per second to reduce unnecessary AI inference operations.

### 8.2 Dataset Preparation

File: `src/computer_vision/dataset_builder.py`

Implemented functionality:

- Loading image grids.
- Automatically separating individual images.
- Cropping and removing image borders.
- Creating class directories.
- Generating consistent image filenames.
- Saving extracted training images.

The initial synthetic dataset was designed around four classes with 25 images per class.

| Class | Images |
|---|---:|
| Spanner | 25 |
| Screwdriver | 25 |
| Pliers | 25 |
| Background | 25 |
| Total | 100 |

### 8.3 AI Model Training

An initial image classification model was trained using Google Teachable Machine.

Training configuration:

| Parameter | Value |
|---|---|
| Model type | Standard image classification |
| Epochs | 50 |
| Batch size | 16 |
| Learning rate | 0.001 |
| Number of classes | 4 |
| Input resolution | 224 × 224 |
| Export format | TensorFlow Keras |

The exported model is loaded locally using TensorFlow.

### 8.4 Tool Classification

File: `src/computer_vision/tool_classifier.py`

Implemented functionality:

- Object-oriented classifier structure.
- Model and label file validation.
- AI model loading.
- Classification label loading.
- BGR to RGB conversion.
- Image resizing and centre cropping.
- Pixel normalisation.
- Tensor preparation.
- AI inference.
- Predicted class extraction.
- Confidence score extraction.

The classifier successfully produced its first prediction:

```text
Predicted tool: Spanner
Confidence: 99.99%
```

This result confirms that the classification pipeline works. It does not represent overall model accuracy because the image was part of the synthetic training dataset.

## 9. Current Project Status

Last updated: 29 December 2026.

| Component | Status |
|---|---|
| Repository setup | Completed |
| Development environment | Completed |
| Research summary draft | Completed – pending review |
| Requirements specification | Pending |
| Formal architecture documentation | Pending |
| Video capture | Completed |
| Video metadata extraction | Completed |
| Frame sampling | Completed |
| Synthetic dataset preparation | Completed |
| Initial model training | Completed |
| Model loading | Completed |
| Image preprocessing | Completed |
| Single-image prediction | Completed |
| Multiple-class functional testing | In progress |
| Video classification integration | Pending |
| Timestamped prediction logging | Pending |
| Action recognition | Pending |
| Speech recognition | Awaiting development update |
| Diagnostic decision detection | Pending |
| Event processing | Pending |
| Database integration | Pending |
| Process mining | Pending |
| Worker review interface | Pending |
| Real-world baseline evaluation | Pending |
| Model improvement and retesting | Pending |
| Final evaluation | Pending |

## 10. Installation and Setup

### 10.1 Clone the Repository

```powershell
git clone https://github.com/mathewpio16-wq/BMW-WPI.git
cd BMW-WPI
```

Repository access must be granted before cloning.

### 10.2 Select the Development Branch

```powershell
git checkout develop
```

Computer vision development:

```powershell
git checkout feature/computer-vision
```

Speech recognition development:

```powershell
git checkout feature/speech-recognition
```

### 10.3 Create a Virtual Environment

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
```

### 10.4 Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

Then activate the environment again.

### 10.5 Install Dependencies

On the computer vision branch:

```powershell
python -m pip install -r requirements.txt
```

Verify the installed dependencies:

```powershell
python -m pip check
```

The expected output is:

```text
No broken requirements found.
```

Dependencies on other branches may differ until changes are merged into the development branch.

## 11. Running the Application Components

### Video Capture

```powershell
python -m src.computer_vision.video_capture
```

### Dataset Builder

```powershell
python -m src.computer_vision.dataset_builder
```

### Tool Classifier

```powershell
python -m src.computer_vision.tool_classifier
```

The relevant video, image and model files must be available locally before running these components.

## 12. Git Branching Strategy

| Branch | Purpose |
|---|---|
| main | Stable project releases |
| develop | Integration of completed components |
| feature/computer-vision | Mathew's computer vision development |
| feature/speech-recognition | Emmanuel's speech recognition development |

Each developer should work on their assigned feature branch.

Changes should be tested before being merged into the development branch. Direct changes to the main branch should be avoided.

### Standard Development Workflow

```powershell
git status
git add <changed-files>
git commit -m "Describe implemented changes"
git push
```

## 13. Next Development Tasks

### Mathew – Computer Vision

- Complete multiple-class functional testing.
- Integrate the classifier with video capture.
- Generate timestamped tool predictions.
- Introduce confidence thresholds.
- Investigate temporal action recognition.
- Collect and label real-world workshop recordings.
- Conduct baseline evaluation.
- Investigate model improvements.
- Develop the process mining component.

### Emmanuel – Speech Recognition

- Research suitable speech recognition models.
- Compare Whisper and Vosk.
- Implement audio extraction from recorded video.
- Implement speech-to-text functionality.
- Generate timestamped transcription results.
- Investigate background noise handling.
- Develop diagnostic decision detection rules.
- Evaluate transcription and decision detection performance.

### Shared Responsibilities

- Finalise the requirements specification.
- Complete architecture documentation.
- Define a shared event log format.
- Integrate visual and speech recognition.
- Implement structured event storage.
- Develop the worker review interface.
- Conduct integrated system testing.
- Complete project documentation and evaluation.

## 14. Project Milestones

| Deadline | Deliverable |
|---|---|
| 18 December 2026 | Research, requirements and architecture |
| 29 January 2027 | Baseline AI performance evaluation |
| 5 March 2027 | Working prototype and model improvement results |
| 19 March 2027 | Final documentation, evaluation and demonstration |

The research, requirements and architecture milestone is currently being recovered alongside prototype development.

## 15. Current Limitations

- The initial model uses synthetic training images.
- Real-world workshop performance has not yet been evaluated.
- Differences between synthetic image backgrounds may influence classification.
- The current model classifies entire images rather than locating individual tools.
- Action recognition has not yet been implemented.
- Speech recognition and computer vision are not yet integrated.
- Model confidence should not be interpreted as measured accuracy.

The official baseline evaluation will use independent, labelled workshop recordings.

## 16. Data Protection and Security

The project must not use confidential BMW information or unauthorised employee recordings.

Workshop recordings should only be collected with participant consent and stored using approved college storage arrangements.

The following files are excluded from GitHub:

- Training and testing datasets.
- Recorded video and audio.
- Trained AI model files.
- Virtual environments.
- Database files.
- Environment variables and credentials.

Participants must retain control over recording and reviewing automatically generated information.

## 17. Project Repository

GitHub: https://github.com/mathewpio16-wq/BMW-WPI

Project status: Active development.

This README will be updated as new components are implemented and tested.