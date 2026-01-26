from dotenv import load_dotenv


def load_env(env_file="../.env"):
    load_dotenv(dotenv_path=env_file)
