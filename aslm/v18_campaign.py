"""Train and evaluate the global spectral student with the V17 distillation protocol."""
from .v17_campaign import main as campaign_main


def main():
    campaign_main(default_architecture="v18")


if __name__=="__main__":main()
