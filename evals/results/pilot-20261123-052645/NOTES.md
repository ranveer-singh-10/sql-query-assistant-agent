# Note on this run

Run before commit eb612d6 ("Check change scripts compile before showing them"). gpt-6-luna's answer to C001
was an `UPDATE ... FROM` whose `JOIN ... ON` referred to the target table, which PostgreSQL rejects. The agent
reported it as answered because change scripts were not compiled at the time; the grader caught it as an
error. The agent now compiles every change script with `PREPARE` and feeds errors back for a retry.
See pilot-20261123-052847 for the run after the fix.
