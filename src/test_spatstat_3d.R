suppressPackageStartupMessages({
  library(spatstat.geom)
})

cat("loaded spatstat.geom\n")

b <- box3(c(0, 100), c(0, 100), c(0, 100))
cat("created box3\n")

X <- pp3(
  x = c(10, 20, 30),
  y = c(15, 25, 35),
  z = c( 5, 10, 15),
  box = b,
  marks = factor(c("A", "B", "A"))
)

cat("created pp3\n")
print(X)