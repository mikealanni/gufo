# Captures can copy while the host keeps running a session

`TextModelRunner` adds `FreezeCheckpoint` and `ThawCheckpoint`. A runner that
can hold its current state for captures returns true from the first, and the
host then continues prefill and decoding while the capture copies. The default
returns false and keeps the previous order.
