import streamlit as st
import os
import tempfile
from pathlib import Path
import config
from tracker import run_tracker
from utils import get_video_info

# Optional: Add Streamlit page config for better appearance
st.set_page_config(page_title="Vehicle Detection & Tracking", page_icon="🚗", layout="wide")

st.title("🚗 Vehicle Detection & Trajectory Tracking")
st.markdown("Upload a video, specify the start and end frames, and get an annotated video along with a CSV of vehicle trajectories.")

uploaded_file = st.file_uploader("Upload a Video (mp4, avi, mov)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save the uploaded file to a temporary location so OpenCV can read it
    temp_dir = tempfile.TemporaryDirectory()
    temp_video_path = Path(temp_dir.name) / uploaded_file.name
    
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success("Video uploaded successfully!")
    
    try:
        # Get video info
        info = get_video_info(str(temp_video_path))
        total_frames = info["total_frames"]
        fps = info["fps"]
        st.write(f"**Video Details:** {info['width']}x{info['height']} @ {fps:.2f} FPS | Total Frames: {total_frames}")
        
        # Frame selection
        col1, col2 = st.columns(2)
        with col1:
            start_frame = st.number_input("Start Frame", min_value=0, max_value=total_frames-1, value=0, step=1)
        with col2:
            end_frame = st.number_input("End Frame (-1 for all)", min_value=-1, max_value=total_frames-1, value=-1, step=1)
            
        # Model Selection (Optional addition for flexibility)
        st.markdown("### Settings")
        yolo_model = st.selectbox("YOLOv8 Model", options=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"], index=0)
        
        if st.button("Start Tracking", type="primary"):
            st.markdown("---")
            with st.spinner("Processing video... This may take a while depending on the video length and model chosen."):
                
                output_dir = str(Path(temp_dir.name) / "output")
                os.makedirs(output_dir, exist_ok=True)
                
                # Run the tracker
                df = run_tracker(
                    video_path=str(temp_video_path),
                    start_frame=start_frame,
                    end_frame=end_frame,
                    conf_threshold=config.CONF_THRESHOLD,
                    iou_threshold=config.IOU_THRESHOLD,
                    yolo_model=yolo_model,
                    output_dir=output_dir,
                    trail_length=config.TRAIL_LENGTH,
                    vehicle_classes=config.VEHICLE_CLASSES,
                )
                
                out_video_path = Path(output_dir) / "annotated_output.mp4"
                out_csv_path = Path(output_dir) / "trajectories.csv"
                
                if out_video_path.exists():
                    with open(out_video_path, "rb") as video_file:
                        st.session_state['video_bytes'] = video_file.read()
                
                if out_csv_path.exists():
                    with open(out_csv_path, "rb") as csv_file:
                        st.session_state['csv_bytes'] = csv_file.read()
                
                st.session_state['total_detections'] = len(df)
                st.session_state['unique_vehicles'] = df['track_id'].nunique()
                st.session_state['summary_df'] = df.head()
                st.session_state['tracking_done'] = True

        if st.session_state.get('tracking_done', False):
            st.success("Tracking completed successfully!")
            
            # Provide download buttons
            st.markdown("### Download Results")
            
            col3, col4 = st.columns(2)
            
            if 'video_bytes' in st.session_state:
                with col3:
                    st.download_button(
                        label="🎥 Download Annotated Video",
                        data=st.session_state['video_bytes'],
                        file_name="annotated_output.mp4",
                        mime="video/mp4"
                    )
            
            if 'csv_bytes' in st.session_state:
                with col4:
                    st.download_button(
                        label="📄 Download Trajectories CSV",
                        data=st.session_state['csv_bytes'],
                        file_name="trajectories.csv",
                        mime="text/csv"
                    )
            
            # Summary table
            st.markdown("### Summary")
            st.write(f"**Total Detections:** {st.session_state['total_detections']}")
            st.write(f"**Unique Vehicles Tracked:** {st.session_state['unique_vehicles']}")
            st.dataframe(st.session_state['summary_df'])
                
    except Exception as e:
        st.error(f"An error occurred: {e}")
