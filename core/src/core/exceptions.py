# Exceptions

class WrongPathPassed(Exception):
    def __init__(self, message:str):
        self.message = message
        super().__init__(f'Wrong file path passed {self.message}')

class WrongBluePrint(Exception):
    def __init__(self):
        super().__init__('Wrong blue print passed')
