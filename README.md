# Smart Parking System

## Overview
The Smart Parking System is an AI-powered, full-stack web application designed to automate and streamline urban parking management. Combining real-time computer vision vehicle detection with a Python web backend and responsive frontend, the system enables users to authenticate, monitor live parking slot occupancy across designated locations (such as Prototype Parking Lot, Marathahalli, and NHCE), detect parking violations, and reserve open spaces efficiently.

## Problem Statement
Urban commercial hubs and institutional campuses experience significant traffic congestion and fuel wastage due to the lack of real-time parking occupancy visibility. Traditional parking facilities rely on manual monitoring, which leads to delayed space allocation, unauthorized parking, and poor utilization of available capacity. This system digitizes user authentication, automated vision-based slot tracking, occupancy analytics, and reservation workflows through an integrated web architecture.

## System Architecture and Workflow
1. AI and Computer Vision Pipeline (main.py, parking_local.py): Extracts video frames, maps parking slot polygon Regions of Interest (ROIs), and runs real-time object detection to classify vehicle occupancy states (Available, Occupied, Reserved) and detect parking violations.
2. Backend and Data Layer (app.py, slots.json): Serves REST APIs, handles user authentication, manages parking lot configurations, and maintains structured slot coordinates and occupancy states.
3. Presentation Layer (auth.html, app.html, dashboard.html, app.css): Provides a responsive web interface featuring user login, nearby location discovery, live occupancy metrics, color-coded interactive slot grids, and real-time monitoring dashboards.
4. Testing (test_app.py): Validates core backend logic, slot state transitions, and application endpoints.

## Key Features
- Automated Vehicle Detection and ROI Mapping: Uses real-time object detection and polygon-based slot mapping to track parking occupancy automatically.
- User Authentication (auth.html): Secure login and access workflow prior to booking or managing parking spaces.
- Multi-Location Parking Discovery: Lists nearby parking facilities (including Prototype Parking Lot, Marathahalli, and NHCE) with live available slot counts and occupancy percentages, plus support for adding new parking lots.
- Interactive Slot Grid (app.html): Visualizes individual parking bays with color-coded status indicators (Available, Occupied, Reserved, Selected) for one-click slot reservation.
- Real-Time Occupancy Analytics (dashboard.html): Displays live counts of available, occupied, and reserved slots alongside overall capacity utilization and alerts.
- Unit and Functional Testing (test_app.py): Includes automated test scripts to verify backend reliability and data consistency.

## Tools and Technologies Used

### AI and Computer Vision
- RF-DETR Nano: Lightweight Real-Time Detection Transformer used for detecting vehicles with low latency.
- Roboflow Inference: Used for deploying and running real-time inference on the RF-DETR Nano model.
- OpenCV / Supervision: Used for video frame extraction, resizing (864x496 reference frame), polygon ROI mapping, and IoU-based vehicle tracking.
- PyTorch / TensorFlow: Deep learning frameworks supporting model execution.

### Backend and Database
- Python (app.py, main.py, parking_local.py, test_app.py): Core programming language used to build the computer vision pipeline and backend logic.
- Flask: Lightweight web framework used to serve REST APIs and render the live monitoring dashboard.
- SQLite / JSON (slots.json): Used for real-time storage of parking slot occupancy states, reservations, and violation alerts (scalable to MySQL/MongoDB).

### Configuration and Frontend
- JSON (slots.json): Used to define and store polygon coordinates and metadata for parking slot layouts.
- HTML5 / CSS3 / JavaScript (app.html, auth.html, dashboard.html, app.css): Used to build the responsive web dashboard for live occupancy tracking, slot reservations, and violation alerts.

## Repository Structure
```text
Smart-Parking-System/
├── app.py                   # Main Flask backend server and REST API route handlers
├── main.py                  # Computer vision inference pipeline and application entry point
├── parking_local.py         # Local parking slot allocation, ROI mapping, and state management module
├── test_app.py              # Automated test suite for verifying backend functionality
├── auth.html                # User authentication and login interface
├── app.html                 # Main parking slot discovery and booking interface
├── dashboard.html           # Live occupancy monitoring and analytics dashboard
├── app.css                  # Stylesheet defining layout, responsiveness, and slot state visuals
├── slots.json               # Parking slot polygon coordinates and general dataset
├── slotsMarathahalli.json   # Location-specific parking slot dataset for Marathahalli
├── Web Application.txt      # Additional application notes and configuration details
├── README.md                # Project documentation
└── [screenshots]            # Application output and UI captures
```

## Future Enhancements
- Full Cloud Database Migration: Transition local JSON/SQLite storage to a centralized MySQL or MongoDB cluster for multi-site enterprise scalability. 
- Automated Billing and QR Verification: Integrate payment gateways and dynamic QR code generation for contactless entry and exit validation. 
