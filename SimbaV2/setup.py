from setuptools import find_packages, setup

# git+/-e lines are not valid requirement specifiers for install_requires;
# those deps are installed via `pip install -r deps/requirements.txt` instead.
with open("deps/requirements.txt") as f:
    install_requires = [
        line.strip()
        for line in f
        if line.strip()
        and not line.startswith(("#", "git+", "-e ", "--"))
    ]


if __name__ == "__main__":
    setup(
        name="scale_rl",
        version="0.1.0",
        url="https://github.com/dojeon-ai/SimbaV2",
        license="Apache License 2.0",
        install_requires=install_requires,
        packages=find_packages(),
        python_requires=">=3.9.0",
        zip_safe=True,
    )
