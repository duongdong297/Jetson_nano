# Real-Time Attendance Tracking System

A lightweight, high-performance attendance tracking system designed for Jetson devices using face detection and recognition with non-blocking SQLite database operations.

## 🎯 Project Overview

This system captures video frames in real-time, performs face detection/recognition inference, and automatically logs employee arrivals and departures with timestamp precision. The architecture emphasizes:

- **Non-blocking writes**: Background daemon thread prevents main thread lockups
- **Thread-safe state**: All mutable state protected by locks
- **Efficient queries**: O(1) indexed lookups for active user tracking
- **Clean separation**: Independent modules for logic (Person A) and monitoring (Person B)
- **Graceful shutdown**: Automatic flush of pending database writes

## 📁 Project Structure

```
d:\databaselogic/
└── app/
    ├── main.py                    # Entry point - starts Pipeline
    ├── backend/
    │   ├── __innit__.py          # Package initialization (exports: AttendanceDB, AttendanceLogic, TIMEOUT_SECONDS)
    │   ├── models.py             # Data models (AttendanceLog dataclass)
    │   ├── database.py           # SQLite manager with async write queue
    │   └── logic.py              # State machine for attendance tracking
    └── core/
        ├── types.py              # Frozen shared data structures (Detection TypedDict)
        └── pipeline.py           # Main orchestrator - frame capture → inference → logic → monitor
```

## 🏗️ Architecture

### Data Flow

```
Camera Frame
    ↓
Pipeline.run() [Orchestrator]
    ├─ Capture frame
    ├─ Run inference (face detection/recognition)
    ├─ AttendanceLogic.process_detections()
    │   ├─ Query active users from DB
    │   ├─ Detect arrivals → enqueue INSERT
    │   ├─ Detect departures (10s timeout) → enqueue UPDATE
    │   └─ Update internal _active_users state
    ├─ Background DB Writer Thread
    │   └─ Execute INSERT/UPDATE queries
    └─ Monitor.update_metrics() [Person B interface]
```

### Core Components

#### **Pipeline** (`app/core/pipeline.py`)
- Single orchestrator managing the real-time processing loop
- Responsibilities: frame capture, inference dispatch, logic/monitor updates
- **No database logic, no UI rendering, no heavy computation**

#### **AttendanceLogic** (`app/backend/logic.py`)
- State machine tracking active users with configurable timeout (default: 10s)
- Detects arrivals → triggers DB INSERT
- Detects departures (after timeout) → triggers DB UPDATE
- **Thread-safe**: All mutable state guarded by `_lock`
- **Efficient**: Uses set difference algorithm - O(n) complexity, no nested loops

#### **AttendanceDB** (`app/backend/database.py`)
- Non-blocking SQLite operations via background daemon thread
- **Schema**: Single table `attendance_logs` with indexed (name) lookups
- **Architecture**:
  - Main thread: Synchronous reads (check_same_thread=False)
  - Background thread: Processes write queue asynchronously
  - Back-pressure: Queue maxsize=200 prevents memory runaway
- **Key Methods**:
  - `insert_time_in(name, time_in)`: Queue INSERT
  - `update_time_out(name, time_out)`: Queue UPDATE
  - `get_open_record_id(name)`: Fast O(1) lookup
  - `flush()`: Block until all writes committed
  - `close()`: Graceful shutdown

#### **Detection Types** (`app/core/types.py`)
- **Frozen contract** between Person A and Person B
- `Detection` TypedDict:
  ```python
  {
      "name": str,           # Recognized person name or "Unknown"
      "track_id": int        # Unique stable ID from object tracker
  }
  ```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- SQLite3 (included with Python)
- OpenCV or equivalent (if running inference)
- Jetson device (recommended) or Ubuntu/Linux

### Installation

```bash
# Clone or navigate to project
cd d:\databaselogic

# Install dependencies (if any)
pip install -r requirements.txt  # (when created)

# Run the system
python app/main.py
```

### Configuration

Key settings in `app/backend/logic.py`:
- `TIMEOUT_SECONDS = 10.0` - Grace period before marking user as departed

## 📊 Database Schema

```sql
CREATE TABLE attendance_logs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    time_in REAL NOT NULL,
    time_out REAL,
    UNIQUE(id)
);

CREATE INDEX idx_name ON attendance_logs(name);
```

## 🧪 Testing

Tests follow a pyramid approach:

### Unit Tests (`app/backend/test_logic.py`)
- Arrival detection logic
- Departure timeout detection
- Unknown face handling
- Active user tracking

### Integration Tests (`app/backend/test_integration.py`)
- AttendanceLogic + AttendanceDB interaction
- Verify records created/updated in database
- Concurrent detection processing

### Edge Cases & Thread Safety (`app/backend/test_integration.py`)
- Rapid detection changes
- Concurrent process_detections() calls
- Clock skew validation
- Timeout boundary conditions
- Graceful shutdown scenarios

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-mock

# Run all tests
pytest app/backend/

# Run specific test file
pytest app/backend/test_logic.py -v

# Run with coverage
pytest app/backend/ --cov=app
```

## 🔄 State Machine (AttendanceLogic)

```
[Unknown User]
    ↓ (Detection received)
[Active] → INSERT record with time_in
    ↓
[Tracking] → Refresh timestamp on each frame
    ↓
[Timeout] (10s no detection)
    ↓
[Departed] → UPDATE record with time_out
```

### Time Tracking

- **time_in**: Unix timestamp when user first detected
- **time_out**: NULL while active, populated when departed (after 10s timeout)
- **Query active users**: `SELECT * FROM attendance_logs WHERE time_out IS NULL`

## 🔒 Thread Safety

- **AttendanceLogic**: Uses `threading.Lock()` protecting `_active_users` dict
- **AttendanceDB**: 
  - SQLite opened with `check_same_thread=False`
  - Daemon writer thread drains write queue safely
  - Synchronous read lock prevents race conditions

## 📝 Design Patterns

1. **Dependency Injection** - AttendanceLogic receives AttendanceDB instance
2. **State Machine** - Timeout-based transitions (no polling)
3. **Non-blocking Queue** - Background worker prevents main thread stalls
4. **Frozen Types** - Shared contracts don't change without team agreement
5. **Graceful Shutdown** - `flush()` ensures no data loss on exit
6. **Indexed Lookups** - O(1) performance for active user queries

## 🛠️ Development

### Code Style
- Use type hints
- Document complex logic with docstrings
- Keep modules focused (single responsibility)

### Adding New Features
1. Update [core/types.py](app/core/types.py) if adding new detection fields
2. Implement in appropriate backend module
3. Add unit tests before integration
4. Update Pipeline orchestrator if needed

### Common Tasks

**Add a new scheduled task:**
- Implement in TaskScheduler (when created)
- Add to Pipeline initialization
- Set interval and callback

**Add a new database field:**
- Update `AttendanceLog` in [models.py](app/backend/models.py)
- Migrate schema in [database.py](app/backend/database.py)
- Add accessor methods to `AttendanceDB`

## 📚 Dependencies

### Core (Minimal)
- Python standard library: `threading`, `sqlite3`, `dataclasses`, `time`

### Optional
- `pytest` - Testing framework
- `pytest-mock` - Mocking utilities
- `opencv-python` - Face detection (when implemented)
- `numpy` - For inference (when implemented)

## 🐛 Troubleshooting

### Database Locked Error
- Ensure `flush()` is called before queries from other threads
- Check for threads not closing connections

### High Latency/Frame Drops
- Monitor queue depth in database.py
- Check inference latency
- Verify timeout settings aren't too short

### Missing Detections
- Validate inference model is loaded correctly
- Check camera frame capture
- Review Detection parsing in pipeline

## 📖 References

- **Person A** (backend logic & database):
  - [logic.py](app/backend/logic.py) - State machine
  - [database.py](app/backend/database.py) - SQLite manager
  - [models.py](app/backend/models.py) - Data structures

- **Person B** (monitoring & UI):
  - Uses Detection types from [core/types.py](app/core/types.py)
  - Receives metrics from Pipeline
  - Renders frames separately

## 📄 License

Internal use only.

## ✉️ Support

Contact development team for questions or issues.
