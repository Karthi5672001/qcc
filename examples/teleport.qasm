OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];
creg c[3];

// State to teleport
h q[0];

// Bell pair shared between q[1] and q[2]
h q[1];
cx q[1],q[2];

// Bell-basis measurement
cx q[0],q[1];
h q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];

// Feed-forward corrections
if (c==1) x q[2];
if (c==2) z q[2];

measure q[2] -> c[2];
