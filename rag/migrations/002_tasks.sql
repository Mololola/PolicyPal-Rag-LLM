-- Study tasks the agent can list and create (Phase 5).
CREATE TABLE IF NOT EXISTS tasks (
    id         serial PRIMARY KEY,
    title      text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
