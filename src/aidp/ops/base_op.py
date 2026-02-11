from typing import Optional, Callable


class OP:
    def __init__(
        self, 
        text_map: Optional[Callable[[dict], str]] = None,
    ):
        """
        Base class of operators.
        """
        self.text_map = text_map
        
    def get_text(self, sample: dict) -> str:
        """
        Get text from sample.
        """
        if self.text_map and callable(self.text_map):
            return self.text_map(sample)
        raise ValueError("text_map must is not callable or not provided.")
        

class Generator(OP):
    def __init__(self, text_map: Optional[Callable[[dict], str]] = None):
        super(Generator, self).__init__(text_map=text_map)
        
        
class Selector(OP):
    def __init__(self, text_map: Optional[Callable[[dict], str]] = None):
        super(Selector, self).__init__(text_map=text_map)


class Deduplicator(OP):
    def __init__(self, text_map: Optional[Callable[[dict], str]] = None):
        super(Deduplicator, self).__init__(text_map=text_map)

class Evaluator(OP):
    def __init__(self, text_map: Optional[Callable[[dict], str]] = None):
        super(Evaluator, self).__init__(text_map=text_map)
        