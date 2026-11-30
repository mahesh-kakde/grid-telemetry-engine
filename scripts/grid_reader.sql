ALTER ROLE grid_reader WITH LOGIN PASSWORD 'password-redacted' VALID UNTIL 'infinity';
GRANT CONNECT ON DATABASE postgres TO grid_reader;

SELECT rolname, rolcanlogin, rolvaliduntil, rolbypassrls
FROM pg_roles
WHERE rolname = 'grid_reader';