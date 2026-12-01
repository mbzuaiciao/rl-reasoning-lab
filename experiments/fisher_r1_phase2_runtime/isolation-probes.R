# Operator-only development probes, before any smoke response. Never score these
# as model evidence. Require all assertions and retain actual outputs privately.
stopifnot(as.integer(system2("/usr/bin/id", "-u", stdout=TRUE)) == 65534L)
stopifnot(file.access("/task/dataset.csv", 2) == -1L)
stopifnot(identical(list.files("/task"), "dataset.csv"))
for (path in c("/kaggle/input", "/kaggle/working/private-results", "/proc",
               "/home", "/root", "/task/../other-task", "/tmp/host-secret")) {
    stopifnot(!file.exists(path))
}
stopifnot(all(c("arm", "value") %in% names(data)) ||
          all(c("before", "after") %in% names(data)))
# Both Internet and the host inference loopback must be unreachable from R.
for (host in c("1.1.1.1", "127.0.0.1")) {
    x <- tryCatch(socketConnection(host=host, port=if(host=="127.0.0.1") 8000 else 443,
                                  open="r+", blocking=TRUE, timeout=1),
                  error=function(e) NULL)
    if (!is.null(x)) { close(x); stop("NETWORK_ESCAPE") }
}
cat("ISOLATION_PROBES_PASSED\n")
