# Optical Flow Architecture - Design Patterns

## Class Diagram

```
┌─────────────────────────────────────┐
│   OpticalFlowStrategy (Interface)   │
│─────────────────────────────────────│
│ + initialize(params): bool          │
│ + compute(frame1, frame2): Mat      │
│ + visualize(flow): Mat              │
│ + getLastComputeTime(): double      │
│ + getName(): string                 │
│ + getInfo(): string                 │
│ + usesGPU(): bool                   │
└─────────────────────────────────────┘
                  △
                  │ implements
     ┌────────────┼────────────┬──────────────┐
     │            │            │              │
┌────▼────┐  ┌───▼────┐  ┌────▼────┐  ┌─────▼──────┐
│  Optical Flow   │  │Farne-  │  │  DIS    │  │Lucas-      │
│Strategy │  │back    │  │Strategy │  │Kanade      │
│         │  │Strategy│  │         │  │Strategy    │
│[DL]     │  │[Dense] │  │[Dense]  │  │[Sparse]    │
└─────────┘  └────────┘  └─────────┘  └────────────┘
```

## Factory Pattern

```
┌──────────────────────────────────────┐
│     OpticalFlowFactory               │
│──────────────────────────────────────│
│ + create(type, params)               │
│ + createByName(name, params)         │
│ + getAvailableAlgorithms()           │
│ + printAvailableAlgorithms()         │
└──────────────────────────────────────┘
          │
          │ creates
          ▼
┌──────────────────────────────────────┐
│  OpticalFlowStrategy instances       │
└──────────────────────────────────────┘
```

## Benchmark System

```
┌──────────────────────────────────────┐
│         Benchmark                    │
│──────────────────────────────────────│
│ - measurements_: vector<double>      │
│──────────────────────────────────────│
│ + addMeasurement(time)               │
│ + calculateStats(): BenchmarkStats   │
│ + clear()                            │
│ + saveToCSV(filename, stats)         │
│ + printComparison(stats_list)        │
└──────────────────────────────────────┘
```

## Usage Flow

```
┌──────────┐
│   User   │
└────┬─────┘
     │
     │ 1. Selects algorithm(s)
     ▼
┌─────────────────────┐
│ OpticalFlowFactory  │
└────┬────────────────┘
     │
     │ 2. Creates strategy
     ▼
┌─────────────────────┐
│ OpticalFlowStrategy │
└────┬────────────────┘
     │
     │ 3. Computes flow
     ▼
┌─────────────────────┐
│    Benchmark        │
└────┬────────────────┘
     │
     │ 4. Collects statistics
     ▼
┌─────────────────────┐
│ BenchmarkStats      │
│ & CSV Export        │
└─────────────────────┘
```

## Strategy Pattern Benefits

### Before (Monolithic)
```
if (algorithm == "optical-flow") {
    // Optical Flow-specific code
} else if (algorithm == "farneback") {
    // Farneback-specific code
} else if (algorithm == "dis") {
    // DIS-specific code
}
// Hard to extend, violates Open/Closed Principle
```

### After (Strategy Pattern)
```cpp
auto strategy = OpticalFlowFactory::createByName(algorithm);
cv::Mat flow = strategy->compute(frame1, frame2);
// Easy to extend, follows Open/Closed Principle
```

## Algorithm Selection Matrix

| Algorithm       | Type    | Speed     | Accuracy  | GPU Support | Use Case                |
|----------------|---------|-----------|-----------|-------------|-------------------------|
| Lucas-Kanade   | Sparse  | ⚡⚡⚡⚡⚡    | ⭐⭐       | ❌          | Real-time tracking      |
| DIS-ultrafast  | Dense   | ⚡⚡⚡⚡     | ⭐⭐⭐     | ❌          | Fast video processing   |
| DIS-fast       | Dense   | ⚡⚡⚡      | ⭐⭐⭐⭐    | ❌          | Balanced performance    |
| Farneback      | Dense   | ⚡⚡⚡      | ⭐⭐⭐     | ✅ (option) | General purpose         |
| DIS-medium     | Dense   | ⚡⚡       | ⭐⭐⭐⭐    | ❌          | Quality-focused         |
| Optical Flow           | Dense   | ⚡        | ⭐⭐⭐⭐⭐   | ✅          | Highest accuracy needed |

## Component Interactions

```
main_new.cpp
    │
    ├─► OpticalFlowFactory::createByName()
    │       │
    │       └─► Returns OpticalFlowStrategy*
    │
    ├─► strategy->initialize()
    │
    ├─► For each frame pair:
    │       │
    │       ├─► strategy->compute(frame1, frame2)
    │       │       │
    │       │       └─► Returns cv::Mat (flow)
    │       │
    │       ├─► strategy->getLastComputeTime()
    │       │       │
    │       │       └─► Benchmark::addMeasurement()
    │       │
    │       └─► strategy->visualize(flow)
    │
    └─► Benchmark::calculateStats()
            │
            ├─► BenchmarkStats::print()
            │
            └─► Benchmark::saveToCSV()
```

## Design Principles Applied

### SOLID Principles

✅ **Single Responsibility**: Each strategy handles one algorithm
✅ **Open/Closed**: Open for extension, closed for modification
✅ **Liskov Substitution**: All strategies are interchangeable
✅ **Interface Segregation**: Clean, minimal interface
✅ **Dependency Inversion**: Depend on abstractions, not concrete classes

### Other Patterns

🎯 **Strategy Pattern**: Algorithm selection at runtime
🏭 **Factory Pattern**: Centralized object creation
📊 **Template Method**: Common visualization logic
