"""Two isolated trajectory processes. Credentials and request budget stay in the parent."""

import json, logging, multiprocessing, threading, time
from concurrent.futures import ThreadPoolExecutor
from suite_config import save
from suite_runtime import Gateway, ResponsesModel, PilotStopped, trajectory
from responses_adapter import TaskRejection, REJECTIONS


def send(conn, data):
    conn.send_bytes(json.dumps(data, ensure_ascii=False, default=str).encode())


def receive(conn):
    return json.loads(conn.recv_bytes())


def worker(pipe, args, base):
    logging.disable(logging.INFO)
    g = Gateway(args, base)
    ready = False

    def request(llm, prompt):
        send(pipe, ["request", llm.role, llm._build_messages(prompt)])
        reply = receive(pipe)
        if reply is None:
            raise EOFError("Parent stopped while waiting for model")
        if isinstance(reply,dict) and reply.get("error") in REJECTIONS:
            raise REJECTIONS[reply["error"]](reply["error"])
        answer, n, m = reply
        llm._update_token_usage(n, m)
        g.calls += 1
        return answer

    g.request = request
    try:
        while True:
            job = receive(pipe)
            if not job:
                return
            if job[0] == "8qa" and not ready and not g.smoke:
                from suite import ensure_retriever

                ensure_retriever()
                ready = True
            try:
                outcome = trajectory(g, *job)
            except TaskRejection as exc:
                # Unwind task hooks and environment before accepting another job.
                send(pipe, ["deferred", exc.reason])
            else:
                send(pipe, ["done", outcome])
    except EOFError:
        return
    except BaseException as exc:
        try:
            send(pipe, ["failed", type(exc).__name__, str(exc)[:300]])
        except (EOFError, OSError):
            pass  # Parent already closed the channel following another worker failure.
    finally:
        pipe.close()


class Dual:
    def __init__(self, g):
        self.g = g
        self.pool = ThreadPoolExecutor(2)
        self.lanes = []
        ctx = multiprocessing.get_context("spawn")
        for i in range(2):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, g.args, g.base))
            p.start()
            b.close()
            self.lanes.append((a, p))
        print("Worker PIDs:", [p.pid for _, p in self.lanes], flush=True)

    def run(self, jobs, *, paired_train=False):
        g = self.g
        rejected_ids = set()
        if paired_train and (getattr(g.args,"stage",None)!="riskfull" or any(
                b not in ("officebench","8qa") or k!="train" for b,k,*_ in jobs)):
            raise ValueError("Invalid paired training scope")
        keys = [(b, k, f, t["id"]) for b, k, t, arm, f, r in jobs]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate task directory")
        pending = iter(enumerate(jobs))
        result = [None] * len(jobs)
        errors = []
        consecutive_rejections = 0
        lock = threading.Lock()

        def lane(i):
            nonlocal consecutive_rejections
            pipe, p = self.lanes[i]
            status = g.base / f"lane-{i + 1}.json"
            try:
                while not g.abort.is_set():
                    with lock:
                        pair = next(pending, None)
                    if pair is None:
                        return
                    if (g.base / "pause.flag").exists():
                        raise PilotStopped("pause.flag requested")
                    j, job = pair
                    b, k, t, arm, folder, rule = job
                    if paired_train:
                        with lock:
                            if t["id"] in rejected_ids:
                                continue
                    out = g.base / b / k / folder / t["id"]
                    can_defer = paired_train or (getattr(g.args,"stage",None) == "riskfull"
                                 and k == "test" and b in ("officebench","8qa"))
                    if can_defer and (out/"deferred.json").exists() and not (out/"result.json").exists():
                        print("Already pending without score:", out.relative_to(g.base), flush=True)
                        continue
                    save(
                        status,
                        dict(
                            pid=p.pid,
                            task=str(out.relative_to(g.base)),
                            started=time.time(),
                        ),
                    )
                    send(pipe, job)
                    while True:
                        if not pipe.poll(360):
                            raise PilotStopped(
                                "No environment response for 360 seconds"
                            )
                        msg = receive(pipe)
                        if msg[0] == "done":
                            result[j] = msg[1]
                            with lock:
                                consecutive_rejections = 0
                            break
                        if can_defer and msg[0] == "deferred" and msg[1] in REJECTIONS:
                            marker = dict(reason=msg[1], time=time.time(),
                                          path=str(out.relative_to(g.base)))
                            save(out / "deferred.json", marker)
                            print("Pending without score:", marker["path"], flush=True)
                            with lock:
                                if paired_train:
                                    rejected_ids.add(t["id"])
                                consecutive_rejections += 1
                                if consecutive_rejections >= 3:
                                    raise PilotStopped("Three consecutive task rejections")
                            break
                        if msg[0] != "request" or msg[1] not in ("agent", "compressor"):
                            raise PilotStopped(str(msg)[:400])
                        model = ResponsesModel(g.args.model, "", g.session, out, msg[1])
                        model._build_messages = lambda prompt: prompt
                        try:
                            answer = g.request(model, msg[2])
                        except TaskRejection as exc:
                            # The optimizer checks the same IDs across all training arms.
                            if not can_defer:
                                raise
                            send(pipe, {"error": exc.reason})
                            continue
                        send(
                            pipe,
                            [
                                answer,
                                model.total_input_tokens,
                                model.total_output_tokens,
                            ],
                        )
            except BaseException as exc:
                with lock:
                    errors.append(exc)
                    g.abort.set()
            finally:
                save(status, dict(pid=p.pid, task="idle"))

        futures = [self.pool.submit(lane, i) for i in range(2)]
        for f in futures:
            f.result()
        if errors:
            raise errors[0]
        return result

    def close(self):
        self.g.abort.set()
        self.pool.shutdown()
        for pipe, p in self.lanes:
            try:
                send(pipe, None)
            except (EOFError, OSError):
                pass
            pipe.close()
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join()


def batch(g, jobs):
    jobs = list(jobs)
    if getattr(g, "dual", None):
        return g.dual.run(jobs)
    return [trajectory(g, *job) for job in jobs]
