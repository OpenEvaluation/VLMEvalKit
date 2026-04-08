# Import the XML parser functionality
from .json_parser import parse_json
from .xml_parser import parse_xml

# Make parse_xml available when importing the package
__all__ = ["parse_json", "parse_xml"]
