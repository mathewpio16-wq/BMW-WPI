import cv2 

def capture_video(source=0):
    camera = cv2.VideoCapture(source)
    
    if not camera.isOpened():
        print("Failed to open camera")
        return 
    
    fps = camera.get(cv2.CAP_PROP_FPS)
    total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps > 0:
        duration = total_frames/fps
    else:
        duration = 0
    
    print(f"FPS: {fps}")
    print(f"Total Frames: {total_frames}")
    print(f"Width: {width}")
    print(f"Height: {height}")
    print(f"Duration: {duration:.2f} seconds")
    
    frame_index = 0
    sampled_frames = 0
    
    target_fps = 5
    frame_interval = max(1, int(fps / target_fps))
    
    while True:
        success, frame = camera.read()
        
        if not success:
            print("End of Video or unable to read frame")
            break
        
        if frame_index % frame_interval == 0:
            sampled_frames += 1
            
            if fps > 0:
                timestamp = frame_index / fps
                print(f"Frame: {frame_index} | Timestamp: {timestamp:.2f}s")
            else:
                print(f"Frame: {frame_index} | Timestamp: unavailable")
        
        cv2.imshow("BMW WPI - Video Capture", frame)
    
        frame_index += 1
    
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        
    camera.release()
    cv2.destroyAllWindows()
    
    print(f"Total processed frames: {frame_index}")
    print(f"Total sampled frames: {sampled_frames}")
    

    
if __name__ == "__main__":
    # capture_video()
    capture_video("data/raw/test.mp4")
    
    
    