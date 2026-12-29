# Rootless Podman for Local Database Labs

## Rootless Execution and Overlay Storage

Running `podman` in rootless mode launches database containers under an unprivileged user namespace without needing a privileged system daemon or `sudo` access. Modern Linux kernels pair rootless `podman` with the native `overlay` storage driver, avoiding slow `vfs` full-copy layers that degrade write performance and consume excessive disk space on mechanical hard drives. Confirm the active setup quickly with `podman info --format '{{.Host.Security.Rootless}} {{.Store.GraphDriverName}}'`.

## Ephemeral Containers with --rm Lifecycle

Local benchmark databases should exist only while tests are actively running. Launching `pgvector/pgvector:pg17` with `podman run -d --rm` guarantees the container and its writable layer disappear automatically the moment `podman stop` runs. Ephemeral lifecycles eliminate forgotten containers occupying RAM after reboot, avoid stale test rows polluting repeat benchmarks, and keep `podman ps -a` clean on laptops with 8 GB RAM.

## Loopback Port Binding and Non-Default Ports

Binding container database ports exclusively to loopback—such as `-p 127.0.0.1:5433:5432`—prevents exposing development PostgreSQL instances on local Wi-Fi interfaces. Choosing a non-default host port like `5433` also avoids collisions with any system-installed PostgreSQL service listening on `5432`, letting multiple isolated benchmark labs declare predictable local connection strings without altering host service configs.

## Readiness Polling with pg_isready

Database containers enter the running state before PostgreSQL finishes initializing its data directory and accepting TCP connections. Shell launcher scripts should poll `podman exec <name> pg_isready -U <user> -d <db>` in a bounded loop with a short timeout rather than sleeping an arbitrary fixed duration. On HDD-backed machines, dynamic readiness polling handles slower cold startups gracefully while proceeding immediately when cached.

## Zero Boot Daemons on 8 GB RAM Systems

Unlike always-on daemon architectures, rootless `podman` consumes zero background RAM when no containers are active. Avoiding autostarting PostgreSQL, Redis, or OpenSearch services at login preserves precious headroom on 8 GB RAM laptops running IDEs, browsers, and local AI agents simultaneously. Heavy JVM engines like OpenSearch should be deferred to optional Phase 2 labs unless a concrete workload justifies their memory footprint.

## Clean Teardown and Image Hygiene

Always stop ephemeral lab containers in both success and failure paths using shell traps or explicit teardown commands so orphan processes never linger after interrupted runs. Periodically inspect `podman images` and prune unused tags to keep disk caches tidy. Documenting exact image tags and environment overrides inside a single helper script keeps local labs reproducible across workstations and contributors.
