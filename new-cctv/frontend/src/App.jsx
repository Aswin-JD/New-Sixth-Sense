import React, { useState, useEffect } from 'react';
import VideoGrid from './components/VideoGrid';
import Dashboard from './components/Dashboard';
import ReportModal from './components/ReportModal';
import './index.css';

function App() {
  const [state, setState] = useState(null);
  const [error, setError] = useState(null);
  const [showReport, setShowReport] = useState(false);

  useEffect(() => {
    // Poll the backend state every 500ms
    const fetchState = async () => {
      try {
        const response = await fetch('http://localhost:8000/api/state');
        if (!response.ok) throw new Error('Network response was not ok');
        const data = await response.json();
        setState(data);
        setError(null);
      } catch (err) {
        console.error("Failed to fetch state:", err);
        setError("Unable to connect to Patrol Monitor Backend.");
      }
    };

    fetchState();
    const intervalId = setInterval(fetchState, 500);
    return () => clearInterval(intervalId);
  }, []);

  const handleResetInspector = async () => {
    try {
      await fetch('http://localhost:8000/api/reset_inspector', {
        method: 'POST',
      });
      // State will update on next poll
    } catch (err) {
      console.error("Failed to reset inspector:", err);
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <div className="header-title">
          <span className="logo-dot"></span>
          <h1>FloorSense Patrol Monitor</h1>
        </div>

        <div className="header-controls">
          {error && <div className="error-badge">{error}</div>}
          {state && (
            <div className="status-badge">
              <span className="fps">{state.engine.fps} FPS</span>
              <span className={`engine-status ${state.engine.running ? 'online' : 'offline'}`}>
                {state.engine.running ? 'ENGINE ONLINE' : 'ENGINE OFFLINE'}
              </span>
            </div>
          )}
          <button className="report-btn" onClick={() => setShowReport(true)}>
            View Report
          </button>
          <button className="reset-btn" onClick={handleResetInspector}>
            Reset Assignment
          </button>
        </div>
      </header>

      <main className="app-main">
        {state ? (
          <>
            <section className="video-section">
              <VideoGrid cameras={state.cameras} />
            </section>

            <section className="dashboard-section">
              <Dashboard
                stationStatus={state.station_status}
                alerts={state.alerts}
                routeInfo={state.route_info}
              />
            </section>
          </>
        ) : (
          <div className="loading-state">
            <div className="spinner"></div>
            <p>Connecting to Patrol Engine...</p>
          </div>
        )}
      </main>

      {showReport && <ReportModal onClose={() => setShowReport(false)} />}
    </div>
  );
}

export default App;
