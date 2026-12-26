OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];

// q[0] and q[2] are not adjacent on a line; the router must insert SWAPs
h q[0];
cx q[0],q[2];
h q[2];
