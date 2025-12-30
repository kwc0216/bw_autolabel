import cv2
import mediapipe as mp
import numpy as np
import time
import sys
import os
import json
import threading
import torch
import argparse
import csv


# Add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import the processing module with the correct path
from backend_process.scripts import processing

# Set DNN and Kalman filter to default OFF
processing.use_dnn_correction = False
processing.kalman_filter.use_kalman = False
print("DNN correction and Kalman filter are disabled by default")

# Try to import the websocket server module
try:
    # First, try to import from backend_process directory
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from backend_process import websocket_server
    USE_WEBSOCKETS = True
    print("WebSocket server found in backend_process directory, will use WebSockets to send keypoints")
    
    # Also try to import video websocket server
    try:
        from backend_process import video_websocket
        USE_VIDEO_WEBSOCKET = True
        print("Video WebSocket server found, will stream video frames")
    except ImportError:
        USE_VIDEO_WEBSOCKET = False
        print("Video WebSocket server not found, no video frames will be streamed")
    
except ImportError:
    try:
        # Then try to import from root directory
        import websocket_server
        USE_WEBSOCKETS = True
        print("WebSocket server found in root directory, will use WebSockets to send keypoints")
        
        # Also try to import video websocket server from root
        try:
            import video_websocket
            USE_VIDEO_WEBSOCKET = True
            print("Video WebSocket server found in root, will stream video frames")
        except ImportError:
            USE_VIDEO_WEBSOCKET = False
            print("Video WebSocket server not found in root, no video frames will be streamed")
        
    except ImportError:
        USE_WEBSOCKETS = False
        USE_VIDEO_WEBSOCKET = False
        print("WebSocket server module not found, no keypoints will be shared")

# If websocket is available, start the server in a separate thread
if USE_WEBSOCKETS:
    def start_websocket_server():
        import asyncio
        asyncio.run(websocket_server.main())
    
    # Start the websocket server in a separate thread
    websocket_thread = threading.Thread(target=start_websocket_server, daemon=True)
    websocket_thread.start()
    print("WebSocket server started in background thread")

# If video websocket is available, start the server in a separate thread
if USE_VIDEO_WEBSOCKET:
    def start_video_websocket_server():
        import asyncio
        asyncio.run(video_websocket.main())
    
    # Start the video websocket server in a separate thread
    video_websocket_thread = threading.Thread(target=start_video_websocket_server, daemon=True)
    video_websocket_thread.start()
    print("Video WebSocket server started in background thread")

# Print device info
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Using CPU for all tensor operations")

# Set up argument parser
parser = argparse.ArgumentParser(description='Process video for pose detection and keypoint extraction')
parser.add_argument('--video', type=str, help='Path to video file. If not provided, webcam will be used.')
parser.add_argument('--delay', type=int, default=1, help='Delay between frames in milliseconds (for video files only). Higher values make video play slower.')
parser.add_argument('--loop', action='store_true', help='Loop the video file when it reaches the end.')
parser.add_argument('--frame-rate', type=int, default=30, help='Target frame rate for video processing. Default: 30 fps')
args = parser.parse_args()

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose

# Initialize video source
if args.video:
    # Handle both relative and absolute paths
    video_path = args.video
    
    # Print the raw path provided for debugging
    print(f"Raw video name/path provided: {video_path}")
    
    # Remove any quotes or whitespace that might have been included in the path
    if video_path.startswith('"') and video_path.endswith('"'):
        video_path = video_path[1:-1]  # Remove surrounding quotes
    elif video_path.startswith("'") and video_path.endswith("'"):
        video_path = video_path[1:-1]  # Remove surrounding quotes
    
    video_path = video_path.strip()
    
    # If no path separators in the input, assume it's just a filename and search for it
    if not os.path.sep in video_path and not ('/' in video_path):
        print(f"Searching for video file named: {video_path}")
        
        # Common locations to search for videos
        search_dirs = [
            os.path.dirname(os.path.abspath(__file__)),  # scripts directory
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos"),  # backend_process/videos
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "videos"),  # project_root/videos
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # backend_process
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),  # project root
        ]
        
        found = False
        for directory in search_dirs:
            if os.path.exists(directory):
                potential_path = os.path.join(directory, video_path)
                
                # Check if the file exists directly
                if os.path.exists(potential_path):
                    video_path = potential_path
                    found = True
                    print(f"Found video at: {video_path}")
                    break
                
                # Check if the file exists with common video extensions
                for ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                    if not video_path.endswith(ext):
                        potential_path_with_ext = os.path.join(directory, video_path + ext)
                        if os.path.exists(potential_path_with_ext):
                            video_path = potential_path_with_ext
                            found = True
                            print(f"Found video at: {video_path}")
                            break
                
                if found:
                    break
        
        if not found:
            print(f"Could not find a video named '{video_path}' in any of the common directories")
    
    # Handle both slash types by normalizing path (replace / with \\ on Windows)
    video_path = os.path.normpath(video_path)
    
    if not os.path.isabs(video_path):
        # If relative path, resolve it relative to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        video_path = os.path.join(script_dir, video_path)
    
    # Normalize the path again after joining
    video_path = os.path.normpath(video_path)
    
    print(f"Resolved video path: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"ERROR: Video file not found: {video_path}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Script directory: {os.path.dirname(os.path.abspath(__file__))}")
        print("\nTrying to list available video files:")
        
        # Try to look for video files in common locations
        search_dirs = [
            os.getcwd(),  # Current working directory
            os.path.dirname(os.path.abspath(__file__)),  # Script directory
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos"),  # videos folder in parent directory
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "videos")  # videos folder in project root
        ]
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        found_videos = False
        
        for directory in search_dirs:
            if os.path.exists(directory):
                print(f"\nChecking directory: {directory}")
                files = os.listdir(directory)
                video_files = [f for f in files if os.path.splitext(f)[1].lower() in video_extensions]
                
                if video_files:
                    found_videos = True
                    print("Found video files:")
                    for video in video_files:
                        print(f"  - {video}")
                        print(f"    Use path: {os.path.relpath(os.path.join(directory, video), os.path.dirname(os.path.abspath(__file__)))}")
        
        if not found_videos:
            print("No video files found in common locations.")
        
        print("\nTIP: Make sure to use the correct relative path from the script directory:")
        print("  - For videos in the root folder: ..\\..\\video.mp4")
        print("  - For videos in backend_process folder: ..\\video.mp4")
        print("  - For videos in videos folder in root: ..\\..\\videos\\video.mp4")
        print("  - For videos in scripts folder: video.mp4")
        
        # Fall back to webcam
        print("\nFalling back to webcam input!")
        cap = cv2.VideoCapture(0)
        # Set moderate resolution for webcam
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        print(f"Using video file: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        # Check video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Print video info
        print(f"Video properties:")
        print(f"  - Resolution: {width}x{height}")
        print(f"  - FPS: {fps}")
        print(f"  - Total frames: {frame_count}")
        print(f"  - Duration: {frame_count/fps:.2f} seconds")
        print(f"  - Playback delay: {args.delay}ms per frame")
        
        # Calculate target resolution (maintain aspect ratio)
        target_width = 640  # Fixed width for better performance
        target_height = int(height * (target_width / width))
        print(f"  - Target resolution for processing: {target_width}x{target_height}")
else:
    print("Using webcam as video source")
    cap = cv2.VideoCapture(0)
    # Set moderate resolution to ensure good performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Smaller width
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) # Smaller height

# Check if video source is opened and print resolution
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()
else:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video source opened with resolution: {width}x{height}")

# Print processing mode
print("\n=== Headless Processing Mode ===")
print("Processing video in the background without display.")
print("DNN correction: OFF | Kalman filter: OFF")
print("The program will process all frames and save to CSV automatically.")

# Ensure the frontend_dis directory exists
if not os.path.exists("frontend_dis"):
    os.makedirs("frontend_dis")

# Create videos directory in root if it doesn't exist
videos_root_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "videos")
if not os.path.exists(videos_root_dir):
    os.makedirs(videos_root_dir)
    print(f"Created videos directory at: {videos_root_dir}")

# Create videos directory in backend_process if it doesn't exist
videos_backend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos")
if not os.path.exists(videos_backend_dir):
    os.makedirs(videos_backend_dir)
    print(f"Created videos directory at: {videos_backend_dir}")

# Create output directory for CSV files if it doesn't exist
output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Created output directory at: {output_dir}")

# Create CSV file for saving keypoints
timestamp = time.strftime("%Y%m%d-%H%M%S")
csv_filename = os.path.join(output_dir, f"keypoints_{timestamp}.csv")
csv_file = open(csv_filename, 'w', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file)

# Write CSV header - frame_number followed by x,y,z for each of the 17 keypoints
header = ['frame_number']
for keypoint_name in processing.OUTPUT_KEYPOINT_ORDER:
    header.extend([f'{keypoint_name}_x', f'{keypoint_name}_y', f'{keypoint_name}_z'])
csv_writer.writerow(header)
print(f"CSV file created: {csv_filename}")
print(f"Will save {len(processing.OUTPUT_KEYPOINT_ORDER)} keypoints per frame")

# Configure BlazePose with world landmarks
try:
    with mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        enable_segmentation=False,
    ) as pose:

        # For video files, calculate frame skipping based on target frame rate
        frame_skip = 1
        if args.video:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if video_fps > args.frame_rate:
                frame_skip = max(1, int(video_fps / args.frame_rate))
                print(f"Video FPS ({video_fps}) > target FPS ({args.frame_rate})")
                print(f"Processing every {frame_skip} frame(s) for better performance")

        frame_count = 0

        while cap.isOpened():
            # Capture frame-by-frame
            success, frame = cap.read()
            if not success:
                if args.video and args.loop:
                    # Reset video to beginning for looping
                    print("End of video reached. Looping back to start.")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_count = 0
                    continue
                else:
                    print("End of video reached or error reading frame.")
                    break
        
            frame_count += 1
        
            # Skip frames for video files based on calculated frame_skip
            if args.video and frame_count % frame_skip != 0:
                continue
        
            # Resize video frames for better performance
            if args.video:
                # Resize to target resolution
                frame = cv2.resize(frame, (target_width, target_height))
        
            # Flip the image horizontally for a selfie-view display (only for webcam)
            if not args.video:
                frame = cv2.flip(frame, 1)
        
            # To improve performance, optionally mark the image as not writeable
            frame.flags.writeable = False
        
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
            # Process the image and detect pose
            results = pose.process(image_rgb)
        
            # Convert RGB back to BGR for OpenCV
            frame.flags.writeable = True
            image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
            # Process pose landmarks if detected
            if results.pose_landmarks:
                # Get world landmarks (3D coordinates)
                if results.pose_world_landmarks:
                    world_landmarks = results.pose_world_landmarks.landmark
                
                    # Get mapped keypoints for CSV saving
                    _, mapped_keypoints = processing.process_frame(image, world_landmarks, return_keypoints=True)

                    # Save the 17 keypoints to CSV file
                    if mapped_keypoints and len(mapped_keypoints) == 17:
                        # Prepare CSV row: frame_number, then all x,y,z coordinates
                        csv_row = [frame_count]
                        for keypoint in mapped_keypoints:
                            csv_row.extend([keypoint[0], keypoint[1], keypoint[2]])
                        csv_writer.writerow(csv_row)

                        # Print progress with percentage
                        if args.video:
                            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            if total_frames > 0:
                                progress = (frame_count / total_frames) * 100
                                if frame_count % 30 == 0:
                                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
                        else:
                            if frame_count % 30 == 0:
                                print(f"Frame {frame_count}: Saved 17 keypoints to CSV")

finally:
    # Close CSV file
    csv_file.close()
    print(f"\n{'='*50}")
    print(f"Processing complete!")
    print(f"Keypoints saved to: {csv_filename}")
    print(f"Total frames processed: {frame_count}")
    print(f"{'='*50}")

# Release resources
cap.release() 