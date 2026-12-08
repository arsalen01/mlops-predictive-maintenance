interface StatusCardProps {
  isFailure: boolean;
  probability?: number;
  riskStatus?: string;
}

export default function StatusCard({ isFailure, probability, riskStatus }: StatusCardProps) {
  return (
    <div className={`result-card ${isFailure ? 'failure' : 'safe'}`}>
      <span className="result-icon">{isFailure ? '⚠️' : '✅'}</span>
      <div className={`result-title ${isFailure ? 'failure' : 'safe'}`}>
        {isFailure ? 'Machine failure risk detected' : 'Machine operating normally'}
      </div>
      {probability !== undefined && (
        <div style={{ marginTop: 12 }}>
          <div className="form-label" style={{ marginBottom: 8 }}>
            Failure probability · {riskStatus ?? (isFailure ? 'high' : 'normal')} risk
          </div>
          <div style={{ position: 'relative', height: 6, background: 'rgba(0,0,0,0.08)', borderRadius: 3, overflow: 'hidden' }}>
            <div style={{
              position: 'absolute',
              inset: '0 auto 0 0',
              width: `${(probability * 100).toFixed(1)}%`,
              background: isFailure ? 'linear-gradient(90deg, #c0392b, #e67e22)' : 'linear-gradient(90deg, #1e7e4e, #24a878)',
              borderRadius: 3,
              transition: 'width 0.8s ease',
            }} />
          </div>
          <div style={{ fontSize: 20, fontWeight: 800, marginTop: 8, color: isFailure ? 'var(--failure)' : 'var(--safe)' }}>
            {(probability * 100).toFixed(1)}%
          </div>
        </div>
      )}
      <p className="result-message">
        {isFailure
          ? 'Review the sensor readings and schedule an inspection if needed.'
          : 'No machine failure risk was detected for these sensor readings.'}
      </p>
    </div>
  );
}
