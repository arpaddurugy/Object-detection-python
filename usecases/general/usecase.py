from core import BaseUseCase


class UseCase(BaseUseCase):
    def prepare_data(self) -> None:
        print("General use case uses pretrained weights - no data needed.")