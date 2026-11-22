"""SQL Query Assistant Agent."""

from dotenv import load_dotenv

# Read API keys from .env once, whichever entry point imports the package. Variables already set in the
# environment win over .env.
load_dotenv(override=False)
