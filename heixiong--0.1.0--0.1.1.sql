-- heixiong 0.1.0 -> 0.1.1
-- No SQL objects change in this release: all 38 functions keep the same names and signatures.
-- The fix (Kendall tau-b now treats -0.0 and +0.0 as tied) is entirely in the shared library,
-- so installing the 0.1.1 library and running ALTER EXTENSION heixiong UPDATE TO '0.1.1' is enough.
-- complain if script is run standalone outside ALTER EXTENSION
\echo Use "ALTER EXTENSION heixiong UPDATE TO '0.1.1'" to load this file. \quit
