import React from 'react';
import './Dashboard.css';

const Dashboard = ({ stationStatus, alerts, routeInfo }) => {
    return (
        <div className="dashboard-container">
            <div className="status-panel">
                <div className="panel-header">
                    <h3>Station Status</h3>
                    {routeInfo.active && (
                        <div className="route-info">
                            <span>Cycles: {routeInfo.cycles}</span>
                        </div>
                    )}
                </div>

                <div className="station-cards">
                    {stationStatus.map((status) => (
                        <StationCard
                            key={status.id}
                            status={status}
                            isNextInRoute={routeInfo.active && routeInfo.route[routeInfo.pointer_idx] === status.id}
                        />
                    ))}
                </div>

                {routeInfo.active && (
                    <div className="route-progress">
                        <span className="route-label">Expected Route sequence:</span>
                        <div className="route-sequence">
                            {routeInfo.route.map((id, index) => (
                                <React.Fragment key={index}>
                                    <span className={index === routeInfo.pointer_idx ? 'active-step' : 'pending-step'}>
                                        S{id}
                                    </span>
                                    {index < routeInfo.route.length - 1 && <span className="arrow">→</span>}
                                </React.Fragment>
                            ))}
                        </div>
                    </div>
                )}
            </div>

            <div className="alert-panel">
                <div className="panel-header">
                    <h3>Live Alert Feed</h3>
                </div>
                <div className="alert-list">
                    {alerts.length === 0 ? (
                        <div className="empty-alerts">No active alerts. Compliance is good.</div>
                    ) : (
                        alerts.map(alert => (
                            <div
                                key={alert.id}
                                className="alert-item"
                                style={{ borderLeftColor: alert.color }}
                            >
                                <span className="alert-msg">{alert.message}</span>
                            </div>
                        ))
                    )}
                </div>
            </div>
        </div>
    );
};

const StationCard = ({ status, isNextInRoute }) => {
    const shortName = status.name.split("–")[0].trim();

    // Color calculation matching Python logic
    const maxGap = 120; // Sync with config.py MAX_STATION_GAP_SECONDS
    let gapColor = '#888';
    let gapLabel = '---';

    if (status.gap_sec !== null) {
        if (status.overdue) {
            gapColor = '#ff4444';
            gapLabel = `${Math.round(status.gap_sec)}s`;
        } else {
            const frac = Math.min(1.0, status.gap_sec / maxGap);
            const r = Math.round(200 * frac);
            const g = Math.round(200 * (1 - frac));
            gapColor = `rgb(${r}, ${g}, 0)`;
            gapLabel = `${Math.round(status.gap_sec)}s`;
        }
    }

    return (
        <div
            className={`station-card ${status.overdue ? 'overdue-pulse' : ''} ${isNextInRoute ? 'next-target' : ''}`}
            style={{ borderColor: status.overdue ? '#ff4444' : '#333' }}
        >
            <div className="card-top">
                <span className="sc-name">{shortName}</span>
                {isNextInRoute && <span className="target-badge">Next Target</span>}
            </div>
            <div className="card-middle">
                <span className="sc-gap" style={{ color: gapColor }}>{gapLabel}</span>
            </div>
            <div className="card-bottom">
                <span className={`sc-status ${status.overdue ? 'error' : 'ok'}`}>
                    {status.overdue ? 'OVERDUE!' : (status.gap_sec !== null ? 'OK' : 'WAITING')}
                </span>
            </div>
        </div>
    );
};

export default Dashboard;
