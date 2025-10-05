

1. Initialize `UGen` instance (Ctor)
2. Construct runtime `ParameterDesc` struct
3. Construct cursors from `ParameterTypes` tuple and runtime parameter states
3. Read parameter state
4. Construct `Options` from [3]
6. `Processor` describes `State` from `Options`
7. Initialize `Cursor`s from `ParameterTypes`
8. Invoke `Processor` with slice of `State` and `Cursor`s.
