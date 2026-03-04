import React, { useState, useEffect } from 'react';
import './ReportModal.css';

const ReportModal = ({ onClose }) => {
    const [report, setReport] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        const fetchReport = async () => {
            try {
                const response = await fetch('http://localhost:8000/api/summary');
                if (!response.ok) throw new Error('Fetch failed');
                const data = await response.json();

                if (data.success) {
                    setReport(data);
                } else {
                    setError(data.error);
                }
            } catch (err) {
                setError("Could not reach background engine.");
            } finally {
                setLoading(false);
            }
        };

        fetchReport();
    }, []);

    const formatTime = (seconds) => {
        if (!seconds) return "0s";
        const m = Math.floor(seconds / 60);
        const s = Math.floor(seconds % 60);
        if (m > 0) return `${m}m ${s}s`;
        return `${s}s`;
    };

    return (
        <div className="modal-overlay" onClick={onClose}>
            <div className="modal-content" onClick={e => e.stopPropagation()}>
                <div className="modal-header">
                    <h2>Patrol Session Report</h2>
                    <button className="close-btn" onClick={onClose}>&times;</button>
                </div>

                <div className="modal-body">
                    {loading ? (
                        <div className="loading-state">
                            <div className="spinner"></div>
                            <p>Compiling stats...</p>
                        </div>
                    ) : error ? (
                        <div className="error-card">
                            <p>Failed to generate report: {error}</p>
                        </div>
                    ) : report && report.stats ? (
                        <div className="report-container">
                            <div className="stats-grid">
                                <StatCard label="Session Duration" value={formatTime(report.stats.duration)} />
                                <StatCard label="Patrol Cycles" value={report.stats.cycles} />
                                <StatCard label="Total Zone Entries" value={report.stats.total} />
                                <StatCard label="Valid Inspections" value={report.stats.valid} highlight="success" />
                                <StatCard label="Rushed (Too Short)" value={report.stats.short} highlight={report.stats.short > 0 ? "warning" : ""} />
                            </div>

                            {report.stats.missed.length > 0 && (
                                <div className="missed-warning">
                                    <strong>Warning:</strong> The following stations were NEVER inspected:
                                    <span className="missed-tags">
                                        {report.stats.missed.map((m, i) => <span key={i} className="missed-tag">{m}</span>)}
                                    </span>
                                </div>
                            )}

                            <h3 className="section-title">Timeline Log</h3>
                            <div className="visit-log">
                                {report.log.length === 0 ? (
                                    <div className="empty-log">No visits recorded yet.</div>
                                ) : (
                                    report.log.map((entry, idx) => (
                                        <div key={idx} className={`log-entry ${entry.counted ? 'counted' : 'rushed'}`}>
                                            <span className="log-station">{entry.station}</span>
                                            <span className="log-dwell">{entry.dwell}s</span>
                                            <span className="log-status">{entry.counted ? '✓ Valid' : '✗ Rushed'}</span>
                                        </div>
                                    ))
                                )}
                            </div>
                        </div>
                    ) : (
                        <p>No report data available.</p>
                    )}
                </div>
            </div>
        </div>
    );
};

const StatCard = ({ label, value, highlight }) => (
    <div className={`stat-card ${highlight || ''}`}>
        <span className="stat-label">{label}</span>
        <span className="stat-value">{value}</span>
    </div>
);

export default ReportModal;
