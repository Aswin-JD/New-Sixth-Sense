import React, { useRef } from 'react';
import './VideoGrid.css';

const VideoGrid = ({ cameras }) => {
    return (
        <div className="video-grid-container">
            {cameras.map((camera) => (
                <VideoTile key={camera.id} camera={camera} />
            ))}
        </div>
    );
};

const VideoTile = ({ camera }) => {
    const imgRef = useRef(null);

    const handleImageClick = async (e) => {
        if (!imgRef.current) return;

        // Calculate click coordinates relative to the image element
        const rect = imgRef.current.getBoundingClientRect();
        const x = Math.round(e.clientX - rect.left);
        const y = Math.round(e.clientY - rect.top);

        try {
            const response = await fetch('http://localhost:8000/api/assign_inspector', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    station_id: camera.id,
                    x: x,
                    y: y,
                    width: Math.round(rect.width),
                    height: Math.round(rect.height)
                })
            });
            const result = await response.json();
            console.log("Assignment response:", result);
        } catch (err) {
            console.error("Failed to assign inspector:", err);
        }
    };

    return (
        <div className={`video-tile ${camera.calibrating ? 'calibrating' : ''}`}>
            <div className="tile-header">
                <span className="station-name">{camera.name}</span>
                {camera.inspector_present && (
                    <span className="badge inspector">Inspector Present</span>
                )}
            </div>

            <div className="video-wrapper">
                <img
                    ref={imgRef}
                    src={`http://localhost:8000/api/video/${camera.id}`}
                    alt={`${camera.name} Feed`}
                    onClick={handleImageClick}
                    className="mjpeg-stream"
                />

                {camera.calibrating && (
                    <div className="calibration-overlay">
                        <div className="spinner-small"></div>
                        <span>Calibrating {camera.calibration_remain}s</span>
                    </div>
                )}
            </div>
        </div>
    );
};

export default VideoGrid;
