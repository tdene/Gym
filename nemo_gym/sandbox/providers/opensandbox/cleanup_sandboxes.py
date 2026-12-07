#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit or delete OpenSandbox sandboxes owned by one exact run and user."""

import argparse
import asyncio
import re
import sys
import urllib.parse
from collections.abc import Mapping
from typing import Any

import aiohttp
import yaml


RUN_METADATA_KEY = "nemo-gym.nvidia.com/run"
USER_METADATA_KEY = "nemo-gym.nvidia.com/user"
REQUEST_TIMEOUT_SECONDS = 30
REAP_CONCURRENCY = 32
REAP_SWEEPS = 3
# A list page that fails is asked for again, as a busy service often answers the next request.
LIST_PAGE_ATTEMPTS = 3
LIST_PAGE_RETRY_SECONDS = 2.0
RETRYABLE_LIST_STATUSES = frozenset({408, 425, 429})
# What list_page returns for a page it could not read; a page's own JSON may be any value, null included.
_FAILED_PAGE = object()
# How a service that does not take the list API's metadata filter answers a listing asked with it.
FILTER_NOT_TAKEN_STATUSES = frozenset({400, 422})


def metadata_filter(scope: Mapping[str, str]) -> str:
    """``scope`` as the value of the list API's ``metadata`` query parameter.

    The parameter holds a query string of its own: ``key=value`` pairs joined by ``&``, with every key and value
    percent-encoded. The HTTP client encodes that whole string once more when it puts it into the request's URL.
    """
    return urllib.parse.urlencode(scope, safe="", quote_via=urllib.parse.quote)


async def cleanup_sandboxes(
    *,
    domain: str,
    protocol: str,
    access_key: str,
    run_id: str,
    user: str,
    reap: bool,
    tls_verify: bool = False,
) -> int:
    """List exact run-owned sandboxes and optionally delete them.

    Returns 0 when the whole listing was read and, with ``reap``, no match is left. A list page that keeps failing
    ends the listing there: the matches listed before it are still deleted, and the result is 1, as more may exist.

    The service is asked for the run's and the user's sandboxes only, through the list API's metadata filter, so a
    listing is as long as the run is large, not as long as everything the access key sees. Each listed sandbox is
    still checked against the run and the user here: the check leaves out what a service lists beyond the filter,
    and cannot find what a service leaves out. A service that does not take the filter is listed without it.
    """
    base_url = domain.strip().rstrip("/")
    if "://" not in base_url:
        base_url = f"{protocol}://{base_url}"
    parsed_url = urllib.parse.urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"invalid OpenSandbox domain: {domain!r}")

    scope = {}
    for key, value in ((RUN_METADATA_KEY, run_id), (USER_METADATA_KEY, user)):
        normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
        scope[key] = normalized[:63].strip("._-") or "metadata"

    connector_kwargs: dict[str, Any] = {"limit": REAP_CONCURRENCY, "limit_per_host": REAP_CONCURRENCY}
    # Same default as the provider's connection.tls_verify: no certificate verification
    # unless asked for, so cells behind a self-signed load balancer work out of the box.
    if not tls_verify:
        connector_kwargs["ssl"] = False
    connector = aiohttp.TCPConnector(**connector_kwargs)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(
        connector=connector,
        headers={"OPEN-SANDBOX-API-KEY": access_key},
        timeout=timeout,
    ) as session:
        # Emptied when the service does not take the filter: the listing then holds every sandbox the key sees.
        list_filter = {"metadata": metadata_filter(scope)}

        async def list_page(page: int) -> object:
            """Read one page of the listing in ``LIST_PAGE_ATTEMPTS`` tries at most; ``_FAILED_PAGE`` if it failed."""
            for attempt in range(1, LIST_PAGE_ATTEMPTS + 1):
                not_taken = False
                try:
                    async with session.get(
                        f"{base_url}/v1/sandboxes",
                        allow_redirects=False,
                        params={"page": page, "pageSize": 100, **list_filter},
                    ) as response:
                        if 200 <= response.status < 300:
                            return await response.json(content_type=None)
                        failure = f"HTTP {response.status}"
                        retry = response.status in RETRYABLE_LIST_STATUSES or response.status >= 500
                        not_taken = response.status in FILTER_NOT_TAKEN_STATUSES
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as error:
                    failure, retry = str(error) or type(error).__name__, True
                if not_taken and list_filter and page == 1:
                    # The first page of a listing shows whether the service takes the filter.
                    print(
                        f"OpenSandbox list request with a metadata filter failed -> {failure}; "
                        "listing every sandbox the access key sees instead",
                        file=sys.stderr,
                    )
                    list_filter.clear()
                    return await list_page(page)
                if not retry or attempt == LIST_PAGE_ATTEMPTS:
                    break
                await asyncio.sleep(LIST_PAGE_RETRY_SECONDS * attempt)
            print(
                f"OpenSandbox list request failed -> {failure} (page {page}, after {attempt} attempt(s))",
                file=sys.stderr,
            )
            return _FAILED_PAGE

        async def list_matches() -> tuple[list[dict[str, Any]], bool]:
            """The matches listed, and whether the whole listing was read."""
            matches: list[dict[str, Any]] = []
            page = 1
            while True:
                payload = await list_page(page)
                if payload is _FAILED_PAGE:
                    return matches, False

                if not isinstance(payload, dict):
                    raise ValueError("OpenSandbox list response must be an object")
                items = payload.get("items")
                pagination = payload.get("pagination")
                if not isinstance(items, list) or not isinstance(pagination, dict):
                    raise ValueError("OpenSandbox list response is missing items or pagination")
                has_next_page = pagination.get("hasNextPage")
                if not isinstance(has_next_page, bool):
                    raise ValueError("OpenSandbox list response is missing pagination.hasNextPage")

                for item in items:
                    if not isinstance(item, dict):
                        raise ValueError("OpenSandbox list response contains an invalid sandbox")
                    metadata = item.get("metadata") or {}
                    if not isinstance(metadata, dict):
                        raise ValueError("OpenSandbox sandbox metadata must be an object")
                    if all(metadata.get(key) == value for key, value in scope.items()):
                        if not isinstance(item.get("id"), str) or not item["id"]:
                            raise ValueError("OpenSandbox list response contains a sandbox without an id")
                        matches.append(item)

                if not has_next_page:
                    return matches, True
                page += 1

        owner = f"run {scope[RUN_METADATA_KEY]!r} and user {scope[USER_METADATA_KEY]!r}"
        incomplete = f"OpenSandbox cleanup failed: the listing is incomplete, more sandboxes of {owner} may exist"
        matches, complete = await list_matches()
        action = "Deleting" if reap else "Would delete"
        print(f"{action} {len(matches)} OpenSandbox sandbox(es) for {owner}")
        if not reap:
            if not complete:
                print(incomplete, file=sys.stderr)
            return 0 if complete else 1

        semaphore = asyncio.Semaphore(REAP_CONCURRENCY)

        async def delete(item: dict[str, Any]) -> int:
            sandbox_id = item["id"]
            url = f"{base_url}/v1/sandboxes/{urllib.parse.quote(sandbox_id, safe='')}"
            async with semaphore:
                try:
                    async with session.delete(url, allow_redirects=False) as response:
                        await response.read()
                        if response.status == 404:
                            print(f"Sandbox {sandbox_id} was already gone")
                            return 0
                        if not 200 <= response.status < 300:
                            print(f"Failed to delete {sandbox_id} -> HTTP {response.status}", file=sys.stderr)
                            return 1
                        print(f"Deleted {sandbox_id} -> HTTP {response.status}")
                        return 0
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as error:
                    print(f"Failed to delete {sandbox_id} -> {error}", file=sys.stderr)
                    return 1

        # Deletes race the cancelled workload's own teardown, and a list taken
        # while the set mutates can skip entries across page boundaries; sweep
        # until a fresh list comes back empty, or a sweep stops progressing. A listing that
        # ended at a failed page is swept the same way: what it did list is deleted, then it
        # is read again.
        for _ in range(REAP_SWEEPS):
            if not matches:
                break
            failures = sum(await asyncio.gather(*(delete(item) for item in matches)))
            if failures == len(matches):
                break
            matches, complete = await list_matches()
        if not matches and complete:
            return 0
        if matches:
            print(f"{len(matches)} OpenSandbox sandbox(es) were not reaped", file=sys.stderr)
        if not complete:
            print(incomplete, file=sys.stderr)
        return 1


def _run(
    parser: argparse.ArgumentParser,
    domain: str,
    access_key: str,
    protocol: str,
    args: argparse.Namespace,
    *,
    tls_verify: bool = False,
) -> int:
    """Run the cleanup and turn its failures into a message and a status."""
    try:
        return asyncio.run(
            cleanup_sandboxes(
                domain=domain,
                protocol=protocol,
                access_key=access_key,
                run_id=args.run_id,
                user=args.user,
                reap=args.reap,
                tls_verify=tls_verify,
            )
        )
    except (aiohttp.ClientError, OSError, TypeError, ValueError) as error:
        print(f"OpenSandbox cleanup failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--connection-config",
        help="YAML file containing sandbox.opensandbox.connection, as an alternative to --domain/--api-key.",
    )
    parser.add_argument("--domain", help="OpenSandbox domain, host or full URL.")
    parser.add_argument("--api-key", help="OpenSandbox access key.")
    parser.add_argument(
        "--protocol",
        default="http",
        choices=("http", "https"),
        help="Scheme for --domain when it carries none (default: http).",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--reap", action="store_true", help="Delete exact matches; otherwise only audit them.")
    parser.add_argument(
        "--tls-verify",
        action="store_true",
        help="Verify the server certificate (off by default, like connection.tls_verify).",
    )
    args = parser.parse_args(argv)

    for name, value in (("run-id", args.run_id), ("user", args.user)):
        if not value.strip():
            parser.error(f"--{name} must not be empty")

    if args.connection_config is None:
        for name, value in (("domain", args.domain), ("api-key", args.api_key)):
            if value is None or not value.strip():
                parser.error(f"--{name} is required when --connection-config is omitted")
        return _run(parser, args.domain.strip(), args.api_key.strip(), args.protocol, args, tls_verify=args.tls_verify)
    for name, value in (("domain", args.domain), ("api-key", args.api_key)):
        if value is not None:
            parser.error(f"--{name} cannot be combined with --connection-config")

    try:
        with open(args.connection_config, encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, Mapping):
            raise ValueError("connection config must contain a YAML object")
        sandbox = config.get("sandbox")
        if not isinstance(sandbox, Mapping):
            raise ValueError("connection config 'sandbox' is required")
        opensandbox = sandbox.get("opensandbox")
        if not isinstance(opensandbox, Mapping):
            raise ValueError("connection config 'sandbox.opensandbox' is required")
        connection = opensandbox.get("connection")
        if not isinstance(connection, Mapping):
            raise ValueError("connection config 'sandbox.opensandbox.connection' is required")

        domain = connection.get("domain")
        access_key = connection.get("api_key")
        protocol = connection.get("protocol") or "http"
        for path, value in (("domain", domain), ("api_key", access_key)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"connection config 'sandbox.opensandbox.connection.{path}' is required")
        if not isinstance(protocol, str) or protocol.strip() not in {"http", "https"}:
            raise ValueError("connection config 'sandbox.opensandbox.connection.protocol' must be http or https")

        tls_verify = bool(connection.get("tls_verify", False)) or args.tls_verify

        return _run(parser, domain.strip(), access_key.strip(), protocol.strip(), args, tls_verify=tls_verify)
    except yaml.YAMLError:
        print("OpenSandbox cleanup failed: invalid YAML connection config", file=sys.stderr)
        return 1
    except (aiohttp.ClientError, OSError, TypeError, ValueError) as error:
        print(f"OpenSandbox cleanup failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
