library(ucminfrust)

hdr <- system.file("include", "ucminfrust_api.h", package = "ucminfrust")
stopifnot(nzchar(hdr), file.exists(hdr))
lines <- readLines(hdr, warn = FALSE)
stopifnot(any(grepl("UCMINFRUST_API_VERSION", lines, fixed = TRUE)))
stopifnot(any(grepl("ucminfrust_load_api", lines, fixed = TRUE)))
