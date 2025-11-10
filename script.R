data <- read.csv("data/Leukaemia Data.csv")

basePCA <- prcomp(data[,3:22285])
basePCA$x
plot(basePCA$x[,1], basePCA$x[,2], col=as.numeric(data$type))
basePCA$x[,1]
basePCA$x[,2]
as.numeric(data$type)
plot1vs2 <- ggplot(basePCA$x, aes(PC1, PC2, PC3, color=data$type)) +
            geom_point() +
            labs(color="Leukaemia Type", title = "Principal Component 1 vs 2")

plot1vs3 <- ggplot(basePCA$x, aes(PC1, PC3, color=data$type)) +
  geom_point() +
  labs(color="Leukaemia Type", title = "Principal Component 1 vs 3")

plot2vs3 <- ggplot(basePCA$x, aes(PC2, PC3, color=data$type)) +
  geom_point() +
  labs(color="Leukaemia Type", title = "Principal Component 2 vs 3")

grid.arrange(plot1vs2, plot2vs3, plot1vs3, ncol=2)

correlation <- rcorr(as.matrix(data[,3:1000]), type="pearson")

adjustedValues <- p.adjust(correlation$P, method="bonferroni")
quantile(adjustedValues, 0.085, na.rm = TRUE)
