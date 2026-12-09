# Exceptions

class WrongPathPassed(Exception):
    def __init__(self, message:str):
        self.message = message
        super().__init__(f'Wrong file path passed {self.message}')
