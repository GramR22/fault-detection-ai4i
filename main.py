from preprocess import p_value
from knn import knn
from logisticReg import logreg
from Gausnb import NB_gaus
from dTree import dtree
def main():
    p_value()
    for i in range(2,10):
        print("--------------------------------------------------")
        print(f"**************___K == {i}___*********************")
        print("--------------------------------------------------")

        knn(i)
    for lr in [0.001, 0.01, 0.1, 1, 10, 100]:
        print("--------------------------------------------------")
        print(f"**************___C == {lr}___*********************")
        print("--------------------------------------------------")
        logreg(lr)
    for i in range(2,10):
        print("--------------------------------------------------")
        print(f"************___depth == {i}___*******************")
        print("--------------------------------------------------")

        dtree(i)
    NB_gaus()


if __name__ == "__main__":
    main()