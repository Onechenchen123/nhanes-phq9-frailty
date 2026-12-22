suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu = "allow")
args <- commandArgs(trailingOnly=TRUE)
csv_path <- if (length(args)>=1) args[1] else "out/analytic_all.csv"
out_csv <- if (length(args)>=2) args[2] else "results/r_survey_results.csv"
d <- read.csv(csv_path, check.names=FALSE)
d <- d[!is.na(d$phq9) & !is.na(d$fi) & !is.na(d$BMXBMI), ]
stopifnot(nrow(d)==11311)
d$y <- as.numeric(d$fi >= 0.25)
d$phq5 <- d$phq9/5
d$age <- as.numeric(d$RIDAGEYR)
d$bmi <- as.numeric(d$BMXBMI)
d$sex <- as.numeric(d$RIAGENDR == 2)
d$race1 <- as.numeric(d$RIDRETH1 == 1); d$race2 <- as.numeric(d$RIDRETH1 == 2)
d$race4 <- as.numeric(d$RIDRETH1 == 4); d$race5 <- as.numeric(d$RIDRETH1 == 5)
d$edu <- as.numeric(d$DMDEDUC2 == 5)
d$marr <- as.numeric(d$DMDMARTL %in% c(1,6))
pir <- d$INDFMPIR; d$pir_miss <- as.numeric(is.na(pir)); pir[is.na(pir)] <- mean(pir, na.rm=TRUE); d$pir <- pir
smk <- d$smoke_curr; d$smk_miss <- as.numeric(is.na(smk)); smk[is.na(smk)] <- 0; d$smk <- smk
drk <- d$drink_ever; d$drk_miss <- as.numeric(is.na(drk)); drk[is.na(drk)] <- 0; d$drk <- drk
act <- d$active_any; d$act_miss <- as.numeric(is.na(act)); act[is.na(act)] <- 0; d$act <- act
des <- svydesign(ids=~SDMVPSU, strata=~SDMVSTRA, weights=~WTMEC_split, nest=TRUE, data=d)
cat("design df:", degf(des), " strata:", length(unique(d$SDMVSTRA)), " PSU:", nrow(unique(d[c("SDMVSTRA","SDMVPSU")])), "\n")
res <- list()
or_row <- function(label, fit, term) {
  b <- coef(fit)[term]; se <- sqrt(vcov(fit)[term,term])
  c(label=label, term=term, beta=unname(b), se=unname(se), OR=exp(unname(b)), lo=exp(unname(b)-1.96*unname(se)), hi=exp(unname(b)+1.96*unname(se)))
}
wrap <- function(mod) {
  covars <- c("age","sex","race1","race2","race4","race5","bmi","edu","marr","pir","pir_miss","smk","smk_miss","drk","drk_miss","act","act_miss")
  c("phq5", covars[1:(mod+3)])
}
# model design variables are added progressively exactly as in Python
m1 <- svyglm(y ~ phq5, design=des, family=quasibinomial())
m2 <- svyglm(y ~ phq5 + age + sex + race1 + race2 + race4 + race5, design=des, family=quasibinomial())
m3 <- svyglm(y ~ phq5 + age + sex + race1 + race2 + race4 + race5 + bmi + edu + marr + pir + pir_miss, design=des, family=quasibinomial())
m4 <- svyglm(y ~ phq5 + age + sex + race1 + race2 + race4 + race5 + bmi + edu + marr + pir + pir_miss + smk + smk_miss + drk + drk_miss + act + act_miss, design=des, family=quasibinomial())
for (i in 1:4) res[[length(res)+1]] <- or_row(paste0("M",i," per5"), list(m1,m2,m3,m4)[[i]], "phq5")
# categorical model M4
d$cat1 <- as.numeric(d$phq9>=5 & d$phq9<=9); d$cat2 <- as.numeric(d$phq9>=10 & d$phq9<=14); d$cat3 <- as.numeric(d$phq9>=15)
des <- svydesign(ids=~SDMVPSU, strata=~SDMVSTRA, weights=~WTMEC_split, nest=TRUE, data=d)
mc <- svyglm(y ~ cat1+cat2+cat3 + age + sex + race1 + race2 + race4 + race5 + bmi + edu + marr + pir + pir_miss + smk + smk_miss + drk + drk_miss + act + act_miss, design=des, family=quasibinomial())
for (t in c("cat1","cat2","cat3")) res[[length(res)+1]] <- or_row("M4 cat", mc, t)
d$dep10 <- as.numeric(d$phq9>=10)
des <- svydesign(ids=~SDMVPSU, strata=~SDMVSTRA, weights=~WTMEC_split, nest=TRUE, data=d)
mb <- svyglm(y ~ dep10 + age + sex + race1 + race2 + race4 + race5 + bmi + edu + marr + pir + pir_miss + smk + smk_miss + drk + drk_miss + act + act_miss, design=des, family=quasibinomial())
res[[length(res)+1]] <- or_row("M4 binary>=10", mb, "dep10")

# RCS basis identical to the Python truncated-power parameterisation
rcs_cols <- function(x, knots=c(0,1,3,12)) {
  x <- as.numeric(x); k <- length(knots); t1 <- knots[1]; tk <- knots[k]; tk1 <- knots[k-1]
  cp <- function(u) ifelse(u>0, u^3, 0)
  scale <- (tk-t1)^2
  out <- list(x)
  for (j in 1:(k-2)) {
    tj <- knots[j]
    c <- (cp(x-tj) - cp(x-tk1)*(tk-tj)/(tk-tk1) + cp(x-tk)*(tk1-tj)/(tk-tk1))/scale
    out[[length(out)+1]] <- c
  }
  do.call(cbind,out)
}
B <- rcs_cols(d$phq9)
colnames(B) <- c("bx1","bx2","bx3")
d$bx1 <- B[,1]; d$bx2 <- B[,2]; d$bx3 <- B[,3]
des <- svydesign(ids=~SDMVPSU, strata=~SDMVSTRA, weights=~WTMEC_split, nest=TRUE, data=d)
mrcs <- svyglm(y ~ bx1+bx2+bx3 + age + sex + race1 + race2 + race4 + race5 + bmi + edu + marr + pir + pir_miss + smk + smk_miss + drk + drk_miss + act + act_miss, design=des, family=quasibinomial())
b <- coef(mrcs); V <- vcov(mrcs)
nl_idx <- c("bx2","bx3")
cat("RCS coefficient names:", paste(names(b), collapse=","), "\n")
cat("RCS vcov dimnames:", paste(rownames(V), collapse=","), "\n")
if (!all(nl_idx %in% names(b))) stop("missing RCS coefficients")
stat <- as.numeric(t(b[nl_idx]) %*% solve(V[nl_idx,nl_idx]) %*% b[nl_idx])
cat("R RCS nonlin chi2=",format(stat,digits=12)," df=2 p=",format(pchisq(stat,2,lower.tail=FALSE),digits=12),"\n")
ref <- rcs_cols(3)
for (xv in c(0,1,5,8,10,12,15,20)) {
  diff <- rcs_cols(xv)-ref
  for (j in 1:3) diff[j] <- diff[j]
  dvec <- setNames(rep(0,length(b)),names(b)); dvec[c("bx1","bx2","bx3")] <- as.numeric(diff)
  lp <- sum(dvec[nl_idx]*b[nl_idx]); # note bx1 is linear x, all three terms contribute; use all three basis coefficients
  lp <- sum(dvec[c("bx1","bx2","bx3")]*b[c("bx1","bx2","bx3")])
  se <- sqrt(as.numeric(t(dvec) %*% V %*% dvec))
  res[[length(res)+1]] <- c(label=paste0("RCS PHQ=",xv), term="contrast", beta=lp, se=se, OR=exp(lp), lo=exp(lp-1.96*se), hi=exp(lp+1.96*se))
}
out <- do.call(rbind,res); out <- as.data.frame(out)
for (nm in c("beta","se","OR","lo","hi")) out[[nm]] <- as.numeric(out[[nm]])
write.csv(out,out_csv,row.names=FALSE)
coef_full <- b
saveRDS(list(coef=coef_full, vcov=V, design_df=degf(des), rcs_chi2=stat), sub("\\.csv$",".rds",out_csv))
print(out, row.names=FALSE, digits=6)
