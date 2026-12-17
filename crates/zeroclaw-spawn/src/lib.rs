//! `zeroclaw-spawn` — the sanctioned interface against `tokio::spawn` for
//! the ZeroClaw workspace.

#![forbid(unsafe_code)]

use std::future::Future;

/// Private re-export root for macro expansion. External crates must not
/// reach through here — it exists solely so `spawn!` can expand without
/// callers needing `tokio`, `tracing`, or `zeroclaw_log` as direct
/// dependencies.
#[doc(hidden)]
pub mod __private {
    pub use ::serde_json;
    pub use ::tokio;
    pub use ::tracing;
    pub use ::zeroclaw_log;
}

tokio::task_local! {
    static ACTIVE_PLUGIN_WAKE_DEPTH: u32;
}

/// Plugin wake-dispatch hops already taken by the current execution lineage.
///
/// Returns `0` for root turns and unrelated tasks. Because [`spawn!`] captures
/// and restores this task-local across every detached Tokio task it creates,
/// child work launched from inside a woken turn (such as `send_message_to_peer`
/// recipient turns or background delegations) inherits the parent's hop depth
/// rather than resetting to a root wake.
#[must_use]
pub fn current_plugin_wake_depth() -> u32 {
    ACTIVE_PLUGIN_WAKE_DEPTH
        .try_with(|depth| *depth)
        .unwrap_or(0)
}

/// Run `future` with `depth` installed as the active plugin wake-dispatch depth.
///
/// Passing `0` installs an explicit zero scope, masking any enclosing depth.
/// Returns the `TaskLocalFuture` directly rather than an `async fn` so large
/// turn futures are not copied onto an extra coroutine frame in debug builds.
pub fn scope_plugin_wake_depth<F: Future>(
    depth: u32,
    future: F,
) -> tokio::task::futures::TaskLocalFuture<u32, F> {
    ACTIVE_PLUGIN_WAKE_DEPTH.scope(depth, future)
}

/// Stable event name for spawn-lifecycle records emitted by [`spawn!`].
/// Exposed so dashboards / queries can match on a single string instead
/// of recomputing it.
pub const TASK_EVENT_NAME: &str = "runtime.task.spawn";

/// The execution key of the turn a task works for (YEPTECHS / YEPAI-1631).
///
/// The caller that opened a gateway turn may name it (`turn_key` on the WS `message`
/// frame). Everything that turn spends is then tagged with the same key: each
/// LiteLLM request carries it as spend-logs metadata and each MCP tool call as a
/// header, so the platform can tie a charge back to the turn — and through the turn
/// to the merchant's task — without matching on tokens or time.
///
/// Held in a task-local and carried across [`spawn!`], so streaming readers and tool
/// sub-tasks spawned by the turn keep it. Absent outside a keyed turn (cron,
/// heartbeat, an older caller): nothing is added then.
pub mod turn {
    use std::future::Future;

    /// LiteLLM proxy header whose JSON object lands in `LiteLLM_SpendLogs.metadata.spend_logs_metadata`.
    pub const LITELLM_SPEND_LOGS_METADATA_HEADER: &str = "x-litellm-spend-logs-metadata";
    /// Header naming the turn on an MCP tool call.
    pub const MCP_TURN_KEY_HEADER: &str = "x-yep-turn-key";
    /// Key inside the spend-logs metadata object.
    pub const SPEND_LOGS_METADATA_FIELD: &str = "yep_turn_key";

    ::tokio::task_local! {
        static TURN_KEY: Option<String>;
    }

    /// The key of the turn this task works for, if any.
    #[must_use]
    pub fn current() -> Option<String> {
        TURN_KEY.try_with(Clone::clone).ok().flatten()
    }

    /// A caller-supplied key, if it is one: 8–80 chars of `[A-Za-z0-9_-]`. Anything else
    /// is dropped rather than repaired, so it can be put in a header or JSON verbatim.
    #[must_use]
    pub fn sanitize(raw: &str) -> Option<String> {
        let key = raw.trim();
        let ok = (8..=80).contains(&key.len())
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        ok.then(|| key.to_string())
    }

    /// The spend-logs metadata header value for `key` (already sanitized, so no escaping).
    #[must_use]
    pub fn spend_logs_metadata(key: &str) -> String {
        format!("{{\"{SPEND_LOGS_METADATA_FIELD}\":\"{key}\"}}")
    }

    /// Run `fut` as part of the turn `key`; with `None`, run it untagged.
    ///
    /// Returns the `TaskLocalFuture` directly (like `scope_plugin_wake_depth`) so large
    /// turn futures are not copied onto an extra coroutine frame.
    pub fn scope<F: Future>(
        key: Option<String>,
        fut: F,
    ) -> ::tokio::task::futures::TaskLocalFuture<Option<String>, F> {
        TURN_KEY.scope(key, fut)
    }
}

/// The tool call a task works for (YEPTECHS / YEPAI-1631, design rounds 7-9).
///
/// Set around each tool's execution with the same id the turn's `tool_call` /
/// `tool_result` events carry, and sent on that tool's MCP requests, so the tool server
/// can tie every write it makes — and its receipt for the call — to the call the
/// platform saw start and return. Carried across [`spawn!`] like the turn key.
pub mod tool_call {
    use std::future::Future;

    /// Header naming the tool call on an MCP request.
    pub const MCP_TOOL_CALL_HEADER: &str = "x-yep-tool-call-id";

    ::tokio::task_local! {
        static TOOL_CALL_ID: Option<String>;
    }

    /// The id of the tool call this task works for, if any.
    #[must_use]
    pub fn current() -> Option<String> {
        TOOL_CALL_ID.try_with(Clone::clone).ok().flatten()
    }

    /// A call id fit for a header: 1-120 chars of `[A-Za-z0-9_.:-]`; anything else is dropped.
    #[must_use]
    pub fn sanitize(raw: &str) -> Option<String> {
        let id = raw.trim();
        let ok = (1..=120).contains(&id.len())
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'));
        ok.then(|| id.to_string())
    }

    /// Run `fut` as part of tool call `id`; with `None`, run it without one.
    pub fn scope<F: Future>(
        id: Option<String>,
        fut: F,
    ) -> ::tokio::task::futures::TaskLocalFuture<Option<String>, F> {
        TOOL_CALL_ID.scope(id, fut)
    }
}

/// Emit one lifecycle record at a runtime-selected level.
///
/// `record!` needs the level as a literal identifier, so each supported level
/// gets its own arm. Lives in a function so [`spawn!`] call sites stay small.
macro_rules! record_at {
    ($level:expr, $event:expr, $msg:expr) => {{
        let level: ::tracing::Level = $level;
        if level == ::tracing::Level::TRACE {
            ::zeroclaw_log::record!(TRACE, $event, $msg);
        } else if level == ::tracing::Level::DEBUG {
            ::zeroclaw_log::record!(DEBUG, $event, $msg);
        } else if level == ::tracing::Level::WARN {
            ::zeroclaw_log::record!(WARN, $event, $msg);
        } else if level == ::tracing::Level::ERROR {
            ::zeroclaw_log::record!(ERROR, $event, $msg);
        } else {
            ::zeroclaw_log::record!(INFO, $event, $msg);
        }
    }};
}

/// Record the `Spawn` lifecycle event for [`spawn!`] in a single non-generic
/// function so macro call sites do not duplicate `serde_json::json!` and
/// `tracing::event!` expansion code across hundreds of spawns.
#[doc(hidden)]
pub fn record_task_spawn(
    level: tracing::Level,
    module: &'static str,
    file: &'static str,
    line: u32,
) {
    record_at!(
        level,
        ::zeroclaw_log::Event::new(TASK_EVENT_NAME, ::zeroclaw_log::Action::Spawn).with_attrs(
            ::serde_json::json!({
                "task_site": format!("{file}:{line}"),
                "task_module": module,
                "_file": file,
                "_line": line,
            })
        ),
        "task spawned"
    );
}

/// Record the `Complete` lifecycle event for [`spawn!`] in a single
/// non-generic function.
#[doc(hidden)]
pub fn record_task_complete(
    level: tracing::Level,
    module: &'static str,
    file: &'static str,
    line: u32,
    started_at: tokio::time::Instant,
) {
    let elapsed_ms = started_at.elapsed().as_millis() as u64;
    record_at!(
        level,
        ::zeroclaw_log::Event::new(TASK_EVENT_NAME, ::zeroclaw_log::Action::Complete)
            .with_outcome(::zeroclaw_log::EventOutcome::Success)
            .with_duration(elapsed_ms)
            .with_attrs(::serde_json::json!({
                "task_site": format!("{file}:{line}"),
                "task_module": module,
                "_file": file,
                "_line": line,
            })),
        "task complete"
    );
}

/// Spawn a task that inherits the caller's span, recording its spawn and
/// its completion at INFO.
///
/// `spawn!(level = DEBUG, future)` records them at that level instead, for
/// tasks spawned so often that their lifecycle at INFO would crowd out
/// everything else.
#[macro_export]
macro_rules! spawn {
    (level = $level:ident, $body:expr) => {{
        use $crate::__private::tracing::Instrument as _;

        // Capture the call-site once. `module_path!`, `file!`, `line!`
        // expand at the spawn point, not inside the spawned task, so
        // both lifecycle records carry the originating location.
        const __ZC_TASK_MODULE: &'static str = module_path!();
        const __ZC_TASK_FILE: &'static str = file!();
        const __ZC_TASK_LINE: u32 = line!();

        // Spawn-time record — fires synchronously on the caller's
        // thread, attributed to whatever span the caller currently has
        // entered.
        $crate::record_task_spawn(
            $crate::__private::tracing::Level::$level,
            __ZC_TASK_MODULE,
            __ZC_TASK_FILE,
            __ZC_TASK_LINE,
        );

        // Wrap the user's future so we can stamp a Complete record when
        // it resolves, and carry any active plugin wake-dispatch hop depth
        // into the detached task so spawned child turns cannot reset it.
        // The wrapper is itself `.in_current_span()`d, so the completion
        // record inherits the same attribution context the caller had at
        // spawn time.
        let __zc_inherited_wake_depth = $crate::current_plugin_wake_depth();
        let __zc_task_started_at = $crate::__private::tokio::time::Instant::now();
        // The spawning turn's key and the tool call it works for ride into the task too
        // (YEPTECHS, see `turn` and `tool_call`).
        let __zc_turn_key = $crate::turn::current();
        let __zc_tool_call = $crate::tool_call::current();
        let __zc_task_future = $crate::turn::scope(
            __zc_turn_key,
            $crate::tool_call::scope(
                __zc_tool_call,
                $crate::scope_plugin_wake_depth(__zc_inherited_wake_depth, async move {
                    let __zc_task_output = { $body }.await;
                    $crate::record_task_complete(
                        $crate::__private::tracing::Level::$level,
                        __ZC_TASK_MODULE,
                        __ZC_TASK_FILE,
                        __ZC_TASK_LINE,
                        __zc_task_started_at,
                    );
                    __zc_task_output
                }),
            ),
        );

        #[expect(
            clippy::disallowed_methods,
            reason = "this macro is the sanctioned wrapper around tokio::spawn"
        )]
        let __zc_spawn_handle = $crate::__private::tokio::spawn(__zc_task_future.in_current_span());
        __zc_spawn_handle
    }};
    ($body:expr) => {
        $crate::spawn!(level = INFO, $body)
    };
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use tracing::{Subscriber, span};
    use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
    use tracing_subscriber::registry::{LookupSpan, Registry};

    /// Layer that records, for every event it sees, the names of every
    /// span on the event's span stack at the moment of recording. Lets
    /// us assert "yes, the spawned task's event saw the caller's span"
    /// without depending on `zeroclaw-log` formatting.
    #[derive(Clone, Default)]
    struct SpanCapture {
        events: Arc<Mutex<Vec<Vec<String>>>>,
    }

    impl<S> Layer<S> for SpanCapture
    where
        S: Subscriber + for<'a> LookupSpan<'a>,
    {
        fn on_event(&self, _event: &tracing::Event<'_>, ctx: Context<'_, S>) {
            let mut stack = Vec::new();
            if let Some(scope) = ctx.event_scope(_event) {
                for span in scope.from_root() {
                    stack.push(span.name().to_string());
                }
            }
            self.events.lock().unwrap().push(stack);
        }
    }

    /// Layer that records the level and message of every lifecycle record
    /// it sees.
    #[derive(Clone, Default)]
    struct LifecycleCapture {
        records: Arc<Mutex<Vec<(tracing::Level, String)>>>,
    }

    impl<S: Subscriber> Layer<S> for LifecycleCapture {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut message = Message(String::new());
            event.record(&mut message);
            if message.0.starts_with("task ") {
                self.records
                    .lock()
                    .unwrap()
                    .push((*event.metadata().level(), message.0));
            }
        }
    }

    #[tokio::test]
    async fn spawn_records_its_lifecycle_at_info_unless_given_a_level() {
        let capture = LifecycleCapture::default();
        let _guard = tracing::subscriber::set_default(Registry::default().with(capture.clone()));

        crate::spawn!(async {}).await.unwrap();
        crate::spawn!(level = DEBUG, async {}).await.unwrap();

        let records = capture.records.lock().unwrap();
        assert_eq!(
            *records,
            [
                (tracing::Level::INFO, "task spawned".to_string()),
                (tracing::Level::INFO, "task complete".to_string()),
                (tracing::Level::DEBUG, "task spawned".to_string()),
                (tracing::Level::DEBUG, "task complete".to_string()),
            ]
        );
    }

    #[tokio::test]
    async fn spawn_returns_future_output() {
        let handle = crate::spawn!(async { 42_u32 });
        assert_eq!(handle.await.unwrap(), 42);
    }

    #[tokio::test]
    async fn spawn_preserves_error_type() {
        let handle = crate::spawn!(async { Err::<(), &'static str>("nope") });
        assert_eq!(handle.await.unwrap(), Err("nope"));
    }

    #[tokio::test]
    async fn spawn_runs_to_completion_with_await_point() {
        let handle = crate::spawn!(async {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            "done"
        });
        assert_eq!(handle.await.unwrap(), "done");
    }

    #[tokio::test]
    async fn spawn_propagates_callers_span_into_task() {
        let capture = SpanCapture::default();
        let subscriber = Registry::default().with(capture.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        let outer = span!(tracing::Level::INFO, "attribution_span");
        let _entered = outer.enter();

        let handle = crate::spawn!(async {
            // Yield once so the task actually re-enters its instrumented
            // span on a different poll than the spawn site.
            tokio::task::yield_now().await;
            tracing::event!(tracing::Level::INFO, "inside_spawned_task");
        });
        handle.await.unwrap();

        drop(_entered);

        let events = capture.events.lock().unwrap();
        // Find the event we emitted from inside the task and assert it
        // saw `attribution_span` on its stack.
        let saw_outer = events
            .iter()
            .any(|stack| stack.iter().any(|name| name == "attribution_span"));
        assert!(
            saw_outer,
            "spawned task lost caller's span; captured stacks: {:?}",
            *events
        );
    }

    #[tokio::test]
    async fn spawn_propagates_plugin_wake_depth_and_explicit_zero_masks_parent() {
        assert_eq!(crate::current_plugin_wake_depth(), 0);

        crate::scope_plugin_wake_depth(2, async {
            assert_eq!(crate::current_plugin_wake_depth(), 2);

            let inherited = crate::spawn!(async {
                tokio::task::yield_now().await;
                crate::current_plugin_wake_depth()
            })
            .await
            .unwrap();
            assert_eq!(inherited, 2);

            let masked = crate::scope_plugin_wake_depth(0, async {
                crate::spawn!(async { crate::current_plugin_wake_depth() })
                    .await
                    .unwrap()
            })
            .await;
            assert_eq!(masked, 0);
        })
        .await;

        assert_eq!(crate::current_plugin_wake_depth(), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn spawn_lifecycle_events_preserve_caller_file_and_line() {
        let _hook_lock = zeroclaw_log::__private_test_hook_lock();
        let mut rx = zeroclaw_log::subscribe_or_install();
        let subscriber = Registry::default().with(zeroclaw_log::LogCaptureLayer);
        let _guard = tracing::subscriber::set_default(subscriber);

        let expected_file = file!();
        let (expected_line, handle) = (line!(), crate::spawn!(async { 7_u8 }));
        assert_eq!(handle.await.unwrap(), 7);

        let mut matched = Vec::new();
        while let Ok(parsed) = rx.try_recv() {
            if parsed["attributes"]["task_site"] == format!("{expected_file}:{expected_line}") {
                matched.push(parsed);
            }
        }
        assert_eq!(
            matched.len(),
            2,
            "expected Spawn and Complete events for call site"
        );
        for event in &matched {
            assert_eq!(
                event["attributes"]["_file"], expected_file,
                "_file must point to the spawn! call site, not the helper: {event}"
            );
            assert_eq!(
                event["attributes"]["_line"], expected_line,
                "_line must point to the spawn! call site, not the helper: {event}"
            );
        }
    }

    #[tokio::test]
    async fn turn_key_is_carried_into_spawned_tasks() {
        let seen = crate::turn::scope(Some("ek_turn_0001".to_string()), async {
            let direct = crate::turn::current();
            let spawned = crate::spawn!(async {
                // and one level further down
                crate::spawn!(async { crate::turn::current() })
                    .await
                    .unwrap()
            })
            .await
            .unwrap();
            (direct, spawned)
        })
        .await;
        assert_eq!(seen.0.as_deref(), Some("ek_turn_0001"));
        assert_eq!(seen.1.as_deref(), Some("ek_turn_0001"));
    }

    #[tokio::test]
    async fn tool_call_id_is_carried_into_spawned_tasks_and_sanitized() {
        let seen = crate::tool_call::scope(Some("call_1".to_string()), async {
            crate::spawn!(async {
                crate::spawn!(async { crate::tool_call::current() })
                    .await
                    .unwrap()
            })
            .await
            .unwrap()
        })
        .await;
        assert_eq!(seen.as_deref(), Some("call_1"));
        assert_eq!(crate::tool_call::current(), None);
        assert_eq!(
            crate::tool_call::sanitize(" toolu_01:a.b-c ").as_deref(),
            Some("toolu_01:a.b-c")
        );
        assert_eq!(crate::tool_call::sanitize("has space"), None);
        assert_eq!(crate::tool_call::sanitize(&"a".repeat(121)), None);
    }

    #[tokio::test]
    async fn no_turn_key_outside_a_keyed_turn() {
        assert_eq!(crate::turn::current(), None);
        let spawned = crate::spawn!(async { crate::turn::current() })
            .await
            .unwrap();
        assert_eq!(spawned, None);
        let untagged = crate::turn::scope(None, async { crate::turn::current() }).await;
        assert_eq!(untagged, None);
    }

    #[test]
    fn turn_key_sanitize_and_header_value() {
        assert_eq!(
            crate::turn::sanitize(" ek_ABC-123_x ").as_deref(),
            Some("ek_ABC-123_x")
        );
        assert_eq!(crate::turn::sanitize("short"), None);
        assert_eq!(crate::turn::sanitize("has space inside"), None);
        assert_eq!(crate::turn::sanitize("quote\"injection\"x"), None);
        assert_eq!(crate::turn::sanitize(&"a".repeat(81)), None);
        assert_eq!(
            crate::turn::spend_logs_metadata("ek_turn_0001"),
            r#"{"yep_turn_key":"ek_turn_0001"}"#
        );
    }
}
