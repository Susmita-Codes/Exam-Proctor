# Smart Online Examination & Proctoring System

An advanced, AI-powered online examination and proctoring system built with Flask, TensorFlow, OpenCV, and MariaDB. This platform enables educational institutions to conduct secure, automated, and cheat-proof online examinations.

## Features

### 1. Advanced Proctoring & AI Verification
- **Facial Recognition Login:** Verifies the user's identity before they can access the dashboard or start an exam using `DeepFace`.
- **Live Video Monitoring:** Captures the student's webcam feed continuously during the exam.
- **Head Pose Estimation:** Tracks the student's head movements to ensure they are looking at the screen.
- **Gaze Tracking:** Monitors eye movements to detect suspicious behavior.
- **Object Detection (YOLOv3):** Scans the camera feed to detect unauthorized objects like cell phones or multiple people in the frame.
- **Tab Switching Detection:** Logs and warns students if they attempt to switch browser tabs during the test.

### 2. Comprehensive Exam Formats
The system supports three types of examinations:
- **Objective (Multiple Choice):** Automated grading with support for negative marking, randomized questions, and bookmarking.
- **Subjective (Written answers):** Manual grading by professors.
- **Practical (Coding/Programming):** Built-in support for 20+ programming language compilers and interpreters.

### 3. Roles & Dashboards
**Professor Dashboard:**
- Create and schedule exams
- Upload questions via CSV
- Monitor students live during exams
- Review detailed proctoring logs (head tracking, eye tracking, object detection alerts)
- Manually grade subjective and practical answers
- Publish results

**Student Dashboard:**
- Secure login and identity verification
- Access scheduled exams
- View past exam history and results
- Report issues

## Tech Stack
- **Backend:** Python 3.10, Flask
- **Database:** MariaDB (via `mysqlclient`)
- **Computer Vision / AI:** OpenCV, TensorFlow/Keras, DeepFace, YOLOv3, Dlib
- **Frontend:** HTML, CSS (Bootstrap), JavaScript, jQuery

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Susmita-Codes/Exam-Proctor.git
   cd Exam-Proctor
   ```

2. **Set up the Database (MariaDB):**
   - Create a database named `quizapp`.
   - Import the provided SQL schema:
     ```bash
     mysql -u root -p quizapp < DB/quizappstructure.sql
     ```

3. **Install Dependencies:**
   It is recommended to use a virtual environment (Python 3.10+):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Download YOLO Weights:**
   Download the YOLOv3 pre-trained weights and place them in the `models/` directory:
   [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights)

5. **Run the Application:**
   ```bash
   python app.py
   ```
   The application will be accessible at `http://127.0.0.1:5000`.

## Directory Structure
- `/app.py` - Core Flask backend application and routing.
- `/camera.py` - Main computer vision and ML pipeline (YOLO, Head Pose, Face Detection).
- `/DB/` - Database SQL dumps.
- `/models/` - Machine learning models and weights.
- `/templates/` - HTML files and dashboard layouts.
- `/static/` - CSS, JavaScript, and static assets.

## Usage
- **To login as a Professor:** Select "Professor" on the login screen.
- **To login as a Student:** Select "Student" on the login screen.
- *Note: Ensure your webcam is enabled and permissions are granted for the facial verification to succeed.*
